"""Verify how missing references are recorded and existing ones checked.

One test executes a recipe in a real kernel. The others replace only this.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import redirect_stdout
from dataclasses import replace
from importlib.util import find_spec
from io import StringIO
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.system_testing import baseline, recipes
from kilin.system_testing.recorded_contracts import AnswerRules
from kilin.system_testing.source_contracts import SourceRules
from tests.kilin.system_testing._suite_support import (
    FIRST, SECOND, RecipesFixture,
)


class TestRecipes(RecipesFixture):

    def _run(self, *experiments, **options):
        """Run the recipes, and return the rows and the usable names."""
        with redirect_stdout(StringIO()) as output:
            selected, rows, eligible = recipes.run_recipes(
                self.suite, experiments or None, **{
                    "enabled": True, "existing": "skip", "backend": "mlx",
                    **options})
        self.output = output.getvalue()
        self.assertEqual([row["experiment"] for row in rows], selected)
        return rows, [path.name.removesuffix("_original")
                      for path in eligible]

    def test_only_missing_references_are_recorded(self):
        for stem in (FIRST, "030_sources", "040_memory"):
            self.recipe(stem)
        rows, eligible = self._run()
        self.assertEqual(self.calls, [
            ("record 030_sources", "mlx"), ("record 040_memory", "mlx")])
        self.assertEqual([row["status"] for row in rows],
                         ["skipped", "skipped", "completed", "completed"])
        self.assertEqual(rows[0]["reason"], "Existing original preserved")
        self.assertEqual(eligible,
                         [FIRST, SECOND, "030_sources", "040_memory"])
        self.assertIn("030_sources completed", self.output)
        self.assertEqual(rows[2]["reference_settings"], {
            "requested": {"backend": "mlx"},
            "effective": {"profile": {"backend": "mlx"}}})

    def test_selection(self):
        self.recipe("030_sources")
        rows, eligible = self._run("030_sources", SECOND)
        self.assertEqual([row["experiment"] for row in rows],
                         [SECOND, "030_sources"])
        self.assertEqual(eligible, [SECOND, "030_sources"])
        with self.assertRaisesRegex(ValueError, "050_none"):
            self._run("050_none")
        for options, message in (({"backend": "cuda"}, "mlx or torch"),
                                 ({"existing": "no"}, "skip or error")):
            with self.assertRaisesRegex(ValueError, message):
                self._run(**options)

    def test_nothing_is_recorded_if_it_is_disabled(self):
        self.recipe("030_sources")
        rows, eligible = self._run(enabled=False)
        self.assertEqual(self.calls, [])
        self.assertEqual(eligible, [FIRST, SECOND])
        self.assertEqual(rows[-1]["reason"],
                         "RUN_GENERATORS is False; no original")

    def test_failure_of_a_recipe_stays_with_it(self):
        for stem in ("030_sources", "040_memory"):
            self.recipe(stem)
        self.failing["record 030_sources"] = RuntimeError("model failed")
        rows, eligible = self._run()
        self.assertEqual((rows[2]["status"], rows[2]["error"]),
                         ("failed", "model failed"))
        self.assertEqual(eligible, [FIRST, SECOND, "040_memory"])
        with patch.object(recipes, "execute_recipe", lambda *a, **o: None):
            rows, _ = self._run("030_sources")
        self.assertEqual(rows[0]["error"],
                         "Generator did not publish a reference.")
        self.failing["record 030_sources"] = KeyboardInterrupt()
        with self.assertRaises(KeyboardInterrupt):
            self._run("030_sources")

    def test_existing_references_are_never_replaced(self):
        self.recipe(FIRST)
        rows, eligible = self._run(existing="error")
        self.assertEqual([row["status"] for row in rows],
                         ["failed", "failed"])
        self.assertEqual((self.calls, eligible), ([], []))
        self.assertTrue(all(path.is_dir() for path in self.originals))

    def test_reference_without_a_recipe(self):
        self.assertEqual(self._run()[1], [FIRST, SECOND])
        self.originals[0].rmdir()
        self.originals[0].write_text("no folder", encoding="utf-8")
        rows, eligible = self._run(FIRST)
        self.assertIn("Invalid original", rows[0]["error"])
        self.assertEqual(eligible, [])

    def test_links_are_refused(self):
        self.originals[0].rmdir()
        try:
            self.originals[0].symlink_to(self.originals[1],
                                         target_is_directory=True)
        except OSError:
            self.skipTest("Links are not available.")
        rows, eligible = self._run(FIRST)
        self.assertIn("Linked original", rows[0]["error"])
        self.assertEqual(eligible, [])

    def test_unusable_references_are_kept_but_not_replayed(self):
        self.recorded_backend = "torch"
        rows, eligible = self._run()
        self.assertTrue(all("Original uses torch, not mlx" in row["error"]
                            for row in rows))
        self.assertEqual(eligible, [])
        self.assertEqual(self._run(backend=None)[1], [FIRST, SECOND])
        self.recorded_backend = "mlx"
        self.invalid.add(self.originals[0])
        rows, eligible = self._run()
        self.assertEqual([row["reference_validation"] for row in rows],
                         ["invalid", "valid"])
        self.assertIn("fixture.invalid", rows[0]["error"])
        self.assertEqual(eligible, [SECOND])
        self.assertTrue(all(path.is_dir() for path in self.originals))

    def test_notes_describe_the_reference_as_it_is(self):
        self.publish(self.originals[0], [
            "Files are unchanged.", "REVIEW: Q01 has no evidence."])
        first, second = self._run()[0]
        self.assertEqual((first["coverage_status"], first["coverage_review"]),
                         ("available", ["REVIEW: Q01 has no evidence."]))
        self.assertEqual((second["coverage_status"],
                          second["coverage_review"]), ("missing", []))
        (self.originals[0] / "sources" / "new.txt").write_text("Changed")
        first, _ = self._run()[0]
        self.assertEqual((first["coverage_status"], first["status"]),
                         ("changed", "skipped"))

    def test_receipt_that_does_not_fit(self):
        path = self.workspaces / f"{FIRST}_reference.json"
        for text in ("{", json.dumps({"reference": f"{SECOND}_original",
                                      "coverage": []}),
                     json.dumps({"reference": f"{FIRST}_original",
                                 "coverage": [None]})):
            path.write_text(text, encoding="utf-8")
            self.assertEqual(recipes.reference_coverage(
                self.workspaces, FIRST), ("invalid", []))
        path.unlink()
        self.assertEqual(recipes.reference_coverage(
            self.workspaces, FIRST), ("missing", []))

    def test_rules_of_the_suite_decide_too(self):
        self.suite = replace(
            self.suite, sources={FIRST: SourceRules(1)},
            answers={SECOND: AnswerRules()})
        with patch.object(type(self.suite), "check_source_recording",
                          side_effect=RuntimeError("Unauthorized path")):
            first, second = self._run()[0]
        self.assertEqual((first["status"], first["error"]),
                         ("failed", "Unauthorized path"))
        self.assertEqual(first["source_contracts"], {
            "status": "failed", "notes": [], "error": "Unauthorized path"})
        self.assertEqual(second["source_contracts"]["status"], "not_run")
        # A reference without answers is something to look at.
        self.assertEqual(second["status"], "skipped")
        self.assertEqual(second["recorded_contracts"]["notes"],
                         ["REVIEW: No recorded asks."])

    def test_reference_with_a_wrong_answer_is_not_replayed(self):
        failed = {"experiment": FIRST, "status": "failed", "notes": [],
                  "error": "Q01: wrong evidence"}
        with patch.object(type(self.suite), "check_recorded_contracts",
                          return_value=failed) as check:
            rows, eligible = self._run(FIRST)
        self.assertEqual((rows[0]["status"], rows[0]["error"]),
                         ("failed", "Q01: wrong evidence"))
        self.assertEqual(rows[0]["recorded_contracts"], failed)
        self.assertEqual(eligible, [])
        # Another KíLín may have recorded it, so an error is no failure.
        self.assertIs(check.call_args.kwargs["strict"], False)


@unittest.skipUnless(find_spec("nbclient") and find_spec("ipykernel"),
                     "Jupyter is not installed.")
class TestKernel(unittest.TestCase):

    def test_recipe_runs_with_the_chosen_backend(self):
        import nbformat

        with TemporaryDirectory() as folder:
            path = Path(folder) / "010_hello_generator.ipynb"
            nbformat.write(nbformat.v4.new_notebook(cells=[
                nbformat.v4.new_code_cell(
                    "import os, sys; from pathlib import Path; "
                    "backend = os.environ.get('KILIN_SYSTEM_TEST_BACKEND')"),
                nbformat.v4.new_code_cell(
                    "Path('seen').write_text(f'{backend} {sys.executable}')"),
            ]), path)
            before = path.read_bytes()
            with patch.dict(os.environ):
                os.environ.pop("KILIN_SYSTEM_TEST_BACKEND", None)
                recipes.execute_recipe(path, 60, backend="torch")
                seen = (Path(folder) / "seen").read_text()
                recipes.execute_recipe(path, 60)
            self.assertTrue(seen.startswith("torch "))
            self.assertTrue((Path(folder) / "seen").read_text().startswith(
                "None "))
            # The recipe is not saved with its outputs.
            self.assertEqual(path.read_bytes(), before)

    def test_error_of_a_cell_ends_the_recipe(self):
        import nbformat
        from nbclient.exceptions import CellExecutionError

        with TemporaryDirectory() as folder:
            path = Path(folder) / "010_hello_generator.ipynb"
            nbformat.write(nbformat.v4.new_notebook(cells=[
                nbformat.v4.new_code_cell("raise RuntimeError('stop')"),
                nbformat.v4.new_code_cell("open('seen', 'w').close()"),
            ]), path)
            with self.assertRaisesRegex(CellExecutionError, "stop"):
                recipes.execute_recipe(path, 60)
            self.assertFalse((Path(folder) / "seen").exists())

    def test_reference_of_the_baseline_is_certified_in_the_kernel(self):
        import nbformat

        runtime, notebooks = {"kilin_version": "0.1.0"}, []

        class Client:
            """Keep the notebook instead of executing it."""

            def __init__(self, notebook, **options):
                notebooks.append(notebook)

            def execute(self, **options):
                """Do nothing."""

        with TemporaryDirectory() as folder:
            workspaces = Path(folder).resolve() / "workspaces"
            workspaces.mkdir()
            path = workspaces / "010_hello_generator.ipynb"
            nbformat.write(nbformat.v4.new_notebook(cells=[
                nbformat.v4.new_code_cell("order.append('recorded')")]), path)
            with patch("nbclient.NotebookClient", Client):
                recipes.execute_recipe(path, backend="mlx", runtime=runtime,
                                       inputs={"recipe": "one"})
            order = []
            self.addCleanup(os.chdir, Path.cwd())
            os.chdir(workspaces)
            with (patch.object(sys, "path", list(sys.path)),
                  patch.object(baseline, "verify_runtime", lambda *arguments:
                               order.append(arguments)),
                  patch.object(baseline, "publish_baseline",
                               lambda *arguments: order.append(arguments))):
                scope = {"order": order}
                for cell in notebooks[0].cells:
                    exec(cell.source, scope)
        # KíLín is checked before the recipe, which ends with the receipt.
        self.assertEqual(order, [
            (None, runtime), "recorded",
            (None, workspaces, "010_hello", runtime, "mlx",
             {"recipe": "one"})])


if __name__ == "__main__":
    unittest.main()
