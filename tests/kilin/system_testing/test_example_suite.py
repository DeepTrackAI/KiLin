"""Run the example suite that users copy, with stand-ins for the models.

The notebooks of the example are executed as they are, in this process. Only
the models, the private environment, Jupyter's output and the notebooks that
present the results are replaced.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import redirect_stdout
from io import StringIO
import json
import os
from pathlib import Path
from shutil import copytree, which
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from kilin.rag import RAGSession
from kilin.retrievals.source_cards import SourceCardIndex
from kilin.system_testing import batch, isolation, recipes, suite_run
from kilin.system_testing.source_identity import git_source, kilin_source
from tests.kilin.system_testing._replay_support import ReplayFixture

_EXAMPLE = Path(__file__).resolve().parents[3] / "examples/system_tests"
_STEMS = ["010_first_chat", "020_lab_notes"]


class TestExampleSuite(unittest.TestCase):

    def setUp(self):
        """Copy the example, and replace what needs a model or Jupyter."""
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name).resolve() / "suite"
        copytree(_EXAMPLE, self.root)
        self.workspaces = self.root / "workspaces"
        models = ReplayFixture()
        models.setUp()
        self.addCleanup(models.doCleanups)
        models.engine.close()
        self.addCleanup(os.chdir, Path.cwd())
        self.environments, real_batch = [], batch.run_batch
        display = SimpleNamespace(HTML=str, display=lambda page: None)
        inventory = {
            "versions": {"application": {"version": "0.1.0"}},
            "kilin_source": kilin_source(), "python": "3", "platform": "any",
            "suite_source": git_source(self.root), "preferences": {}}
        for patcher in (
            models._model(),
            # Summaries of papers would need a model as well.
            patch.object(RAGSession, "_prepare_source_cards",
                         lambda session, *arguments, **options:
                         (SourceCardIndex(()), None)),
            patch.dict(sys.modules, {
                "IPython": SimpleNamespace(display=display),
                "IPython.display": display}),
            patch.object(isolation, "configure_environment",
                         lambda workspaces, plugins=():
                         self.environments.append(workspaces)),
            patch.object(suite_run, "runtime_inventory",
                         lambda root: inventory),
            patch.object(recipes, "execute_recipe",
                         lambda path, *arguments, **options:
                         self._execute(path)),
            patch.object(batch, "run_batch",
                         lambda originals, root, **options: real_batch(
                             originals, root, **{
                                 **options, "run_notebooks": False,
                                 "refresh_notebooks": False})),
        ):
            self.enterContext(patcher)

    def _execute(self, path):
        """Execute the code cells of a notebook in the folder of the file."""
        before = Path.cwd()
        os.chdir(path.parent)
        scope = {}
        notebook = json.loads(path.read_text(encoding="utf-8"))
        for cell in notebook["cells"]:
            if cell["cell_type"] == "code":
                exec(compile("".join(cell["source"]), path.name, "exec"),
                     scope)
        os.chdir(before)
        return scope

    def _run(self):
        with redirect_stdout(StringIO()) as output:
            scope = self._execute(self.root / "run_all.ipynb")
        self.output = output.getvalue()
        return scope["run"]

    def test_first_run_records_and_replays(self):
        run = self._run()
        self.assertEqual(run.selected, _STEMS)
        self.assertEqual([(row["status"], row["error"])
                          for row in run.generation],
                         [("completed", None), ("completed", None)])
        self.assertEqual(run.status, "completed")
        self.assertEqual([row["execution_status"] for row in run.results],
                         ["complete", "complete"])
        # The recipes and the run use the same private environment.
        self.assertEqual(self.environments, [self.workspaces] * 3)
        self.assertEqual({path.name for path in
                          (self.root / "transcripts").iterdir()},
                         {"README.md", *(f"{stem}.md" for stem in _STEMS)})
        self.assertIn("010_first_chat recorded contracts: verified",
                      self.output)
        self.assertIn("Chronological physical source membership checked for "
                      "2 questions.", self.output)
        self.assertEqual(len(list((self.root / "_run_bundles").iterdir())), 1)
        # A second run keeps the references and only replays them.
        before = (self.workspaces / "010_first_chat_reference.json"
                  ).read_bytes()
        run = self._run()
        self.assertEqual([row["status"] for row in run.generation],
                         ["skipped", "skipped"])
        self.assertEqual(run.status, "completed")
        self.assertEqual((self.workspaces / "010_first_chat_reference.json"
                          ).read_bytes(), before)
        self._check_git()

    def _check_git(self):
        """Check which files Git takes, and that it does not change them."""
        if which("git") is None:
            self.skipTest("Git is not installed.")

        def git(*arguments):
            return subprocess.run(
                ["git", "-c", "core.autocrlf=true", *arguments],
                cwd=self.root, capture_output=True, check=True).stdout

        # Another system may have written this file.
        note = (self.workspaces / "010_first_chat_original" / "outputs"
                / "note.txt")
        note.write_bytes(b"first\nsecond\r\n")
        git("init", "-q")
        git("add", "--all")
        files = git("ls-files", "-z").decode("utf-8").split("\0")[:-1]
        kept = {name.split("/")[1] if name.startswith("workspaces/")
                else name.split("/")[0] for name in files}
        self.assertEqual(kept, {
            ".gitattributes", ".gitignore", "README.md", "run_all.ipynb",
            "suite.py", "transcripts", "GENERATOR_FIXTURES.md",
            "020_lab_notes_fixtures",
            *(f"{stem}{suffix}" for stem in _STEMS for suffix in (
                "_generator.ipynb", "_original", "_reference.json"))})
        self.assertFalse([name for name in files if "/indexes/" in name
                          or name.endswith(".lock")])
        for name in files:
            if name.startswith("workspaces/0") and "_generator" not in name:
                self.assertEqual(git("show", f":{name}"),
                                 (self.root / name).read_bytes(), name)

    def test_changed_document_stops_the_run(self):
        path = self.workspaces / "020_lab_notes_fixtures" / "note_may.md"
        path.write_text("Something else.\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "Changed input file: "
                                    "020_lab_notes_fixtures/note_may.md"):
            self._run()
        self.assertEqual(list(self.workspaces.glob("*_original")), [])


if __name__ == "__main__":
    unittest.main()
