"""Run a batch with recorded workspaces, but without starting a kernel."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import redirect_stdout
from hashlib import sha256
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing import Experiment, batch
from kilin.system_testing.analysis import load_report
from tests.kilin.system_testing import _replay_support as replay_tests
from tests.kilin.system_testing._analysis_support import report

NOTEBOOKS = ("comparison", "answers")


class TestRunBatch(unittest.TestCase):
    """Each requested step leaves its result, or its error, in the row."""

    def setUp(self):
        fixture = replay_tests.ReplayFixture()
        self.addCleanup(fixture.doCleanups)
        fixture.setUp()
        fixture._replay_with_evidence()
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.workspaces = self.root / "workspaces"
        self.workspaces.mkdir()
        self.original = self.workspaces / "010_first_original"
        fixture.experiment.workspace.rename(self.original)
        fixture.target.rename(self.workspaces / "010_first_replay")
        self.report = self.workspaces / "010_first_comparison.json"

    def _run(self, *originals, **options):
        choices = {"run_replay": False, "run_comparison": True,
                   "save_reports": True, "overwrite_reports": False,
                   "save_visual_analysis": True, "run_notebooks": False,
                   **options}
        with redirect_stdout(StringIO()):
            return batch.run_batch(list(originals or (self.original,)),
                                   self.root, **choices)

    def test_comparison_is_saved_analyzed_and_summarized(self):
        reports, (row,) = self._run()
        data = Experiment(self.original).compare().data
        self.assertEqual(reports, {"010_first": data})
        self.assertEqual(load_report(self.report), data)
        self.assertEqual(row["reports"], [
            str(self.report), str(self.report.with_suffix(".md"))])
        analysis = self.workspaces / "010_first_analysis.md"
        self.assertEqual(row["analysis"], str(analysis))
        self.assertTrue(analysis.is_file())
        self.assertEqual((row["snapshot"], row["execution_status"]),
                         ("current", "complete"))
        self.assertEqual(row["matched_operations"], len(data["operations"]))
        self.assertEqual(row["questions"], 1)
        self.assertEqual(row["token_f1"], data["summary"]["token_f1"])
        self.assertEqual(row["issue_counts"]["critical"], 0)

        paths = batch.save_batch_summary(self.root, [row], overwrite=False)
        self.assertEqual(json.loads(paths[0].read_text(encoding="utf-8")),
                         json.loads(json.dumps([row])))
        text = paths[1].read_text(encoding="utf-8")
        self.assertIn("Current complete comparisons: **1 / 1**", text)
        self.assertIn("## 010\\_first\\_original", text)
        with self.assertRaises(FileExistsError):
            batch.save_batch_summary(self.root, [row], overwrite=False)
        self.assertEqual(batch.save_batch_summary(
            self.root, [row], overwrite=True), paths)

    def test_errors_of_the_steps_are_kept_apart(self):
        self._run()
        reports, (row,) = self._run()
        self.assertIn("010_first", reports)
        self.assertIn("010_first_comparison", row["save_error"])
        self.assertNotIn("reports", row)
        self.assertEqual(row["status"], "CRITICAL")
        self.assertEqual(row["execution_status"], "blocked")
        self.report.unlink()
        self.report.with_suffix(".md").unlink()
        reports, (row,) = self._run()
        self.assertIsNone(row["save_error"])
        self.assertIn("010_first_analysis.md", row["analysis_error"])
        self.assertIn("analysis_error",
                      [issue["code"] for issue in row["issues"]])

    def test_failed_comparison_does_not_fall_back_to_a_saved_report(self):
        self._run()
        with patch.object(Experiment, "compare",
                          side_effect=ValueError("Not possible")):
            reports, (row,) = self._run(run_notebooks=True)
        self.assertEqual(reports, {})
        self.assertEqual(row["comparison_error"], "Not possible")
        self.assertIsNone(row["snapshot"])
        self.assertEqual({entry["status"] for entry
                          in row["notebooks"].values()}, {"no report"})
        self.assertEqual(row["execution_status"], "blocked")

    def test_missing_workspace_blocks_only_its_own_row(self):
        other = self.workspaces / "020_missing_original"
        reports, rows = self._run(other, self.original)
        self.assertEqual(list(reports), ["020_missing", "010_first"])
        self.assertEqual([row["execution_status"] for row in rows],
                         ["blocked", "complete"])
        reasons = [issue["message"] for issue in rows[0]["issues"]
                   if issue["code"] == "alignment"]
        self.assertEqual(len(reasons), 1)
        self.assertIn("The original 020_missing_original does not exist.",
                      reasons[0])
        _, (row,) = self._run(other, run_replay=True, run_comparison=False)
        self.assertEqual(row["replay_status"], "error")
        self.assertIn("Invalid recording", row["replay_error"])
        self.assertEqual(row["status"], "CRITICAL")

    def test_notebooks_read_exactly_the_compared_data(self):
        seen = []

        def execute(notebook, directory, snapshot, source, timeout):
            environment = {batch.SNAPSHOT_ENV: str(snapshot),
                           batch.SOURCE_ENV: source}
            with patch.dict(os.environ, environment):
                loaded = batch.load_snapshot(self.original)
            seen.append((loaded, snapshot, directory, timeout))
            notebook.metadata["seen"] = len(seen)
            if len(seen) == 2:
                raise RuntimeError("Cell failed")

        with patch.object(batch, "_execute", execute):
            reports, (row,) = self._run(run_notebooks=True,
                                        notebook_timeout=7)
        self.assertEqual(len(seen), 2)
        for (data, source, digest), snapshot, directory, timeout in seen:
            self.assertEqual(data, reports["010_first"])
            self.assertEqual(source, "Current batch comparison")
            self.assertEqual(digest, row["snapshot_sha256"])
            self.assertEqual((directory, timeout), (self.workspaces, 7))
            self.assertFalse(snapshot.exists())
        first, second = (row["notebooks"][kind] for kind in NOTEBOOKS)
        self.assertEqual(first["status"], "executed")
        self.assertEqual((second["status"], second["error"]),
                         ("error", "Cell failed"))
        # What a failed cell had written is kept as well.
        for number, entry in enumerate((first, second), 1):
            saved = json.loads(Path(entry["path"]).read_text("utf-8"))
            self.assertEqual(saved["metadata"]["seen"], number)
        self.assertIn("notebook.answers",
                      [issue["code"] for issue in row["issues"]])

    def test_saved_report_is_shown_but_does_not_count_as_a_run(self):
        self._run()
        with patch.object(batch, "_execute") as execute:
            reports, (row,) = self._run(run_comparison=False,
                                        run_notebooks=True)
        self.assertEqual(execute.call_args.args[3],
                         "Saved historical comparison snapshot")
        self.assertEqual(reports, {"010_first": load_report(self.report)})
        self.assertEqual((row["snapshot"], row["execution_status"]),
                         ("saved", "saved snapshot"))
        self.report.write_text("{}", encoding="utf-8")
        with patch.object(batch, "_execute") as execute:
            reports, (row,) = self._run(run_comparison=False,
                                        run_notebooks=True)
        execute.assert_not_called()
        self.assertEqual(reports, {})
        self.assertIn("format version", row["snapshot_error"])


class TestLoadSnapshot(unittest.TestCase):
    """A notebook that is opened alone shows the saved report."""

    def test_saved_report_beside_the_workspace_is_read(self):
        with TemporaryDirectory() as name:
            folder = Path(name).resolve()
            path = folder / "010_first_comparison.json"
            path.write_text(json.dumps(report()), encoding="utf-8")
            with patch.dict(os.environ):
                os.environ.pop(batch.SNAPSHOT_ENV, None)
                data, source, digest = batch.load_snapshot(
                    folder / "010_first_original")
                for reference in ("__ORIGINAL_WORKSPACE__", "010_first"):
                    with self.subTest(reference=reference), (
                            self.assertRaisesRegex(
                                ValueError, "generated workspace notebook")):
                        batch.load_snapshot(folder / reference)
        self.assertEqual(data, report())
        self.assertIn("not independently revalidated", source)
        self.assertEqual(digest, sha256(batch._canonical_json(
            data).encode("utf-8")).hexdigest())


if __name__ == "__main__":
    unittest.main()
