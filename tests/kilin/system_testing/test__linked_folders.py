"""Refuse a Windows junction wherever a symbolic link is refused.

A reference or a replay behind a link could be another one than its name
says. A junction is such a link too, and Python reports it separately.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import unittest
from unittest.mock import patch

from kilin.system_testing.baseline import recipe_identity
from kilin.system_testing.batch import discover_originals, save_batch_summary
from kilin.system_testing.clearing import clear_originals
from kilin.system_testing.recipe_support import _output_file
from kilin.system_testing.recipes import run_recipes
from kilin.system_testing.recorded_contracts import AnswerRules, check_replays
from kilin.system_testing.source_contracts import (
    SourceRules, check_replay_sources,
)
from tests.kilin.system_testing._suite_support import (
    FIRST, SECOND, RecipesFixture,
)


class TestLinkedFolders(RecipesFixture):

    def setUp(self):
        super().setUp()
        self.linked = set()
        self.enterContext(patch.object(
            Path, "is_junction", autospec=True,
            side_effect=lambda path: path in self.linked))

    def _junction(self, path):
        """Make a folder that looks like a junction from now on."""
        path.mkdir(exist_ok=True, parents=True)
        self.linked.add(path)
        return path

    def test_folder_with_the_workspaces(self):
        self._junction(self.workspaces)
        with self.assertRaisesRegex(ValueError, "real workspace directory"):
            discover_originals(self.workspaces)
        with self.assertRaisesRegex(ValueError, "real summary directory"):
            save_batch_summary(self.workspaces, [], overwrite=False)

    def test_reference(self):
        linked = self._junction(self.originals[0])
        self.assertEqual(discover_originals(self.workspaces),
                         self.originals[1:])
        with redirect_stdout(StringIO()):
            _, rows, eligible = run_recipes(
                self.suite, [FIRST, SECOND], enabled=False,
                existing="skip", backend="mlx")
        self.assertEqual(rows[0]["error"], f"Linked original: {linked}")
        self.assertEqual(eligible, self.originals[1:])

    def test_replay(self):
        self._junction(self.workspaces / f"{FIRST}_replay")
        results = [{"experiment": f"{FIRST}_original",
                    "replay_status": "completed"}]
        for check, rules in (
            (check_replays, AnswerRules()),
            (check_replay_sources, SourceRules(questions=1)),
        ):
            with self.subTest(check=check.__name__):
                row, = check({FIRST: rules}, self.workspaces, results)
                self.assertEqual(row["status"], "failed")
                self.assertRegex(row["error"], "replay directory")

    def test_input_files(self):
        fixtures = self.workspaces / f"{FIRST}_fixtures"
        self._junction(fixtures / "more")
        with self.assertRaisesRegex(ValueError, "Linked fixture: "):
            recipe_identity(self.workspaces, FIRST)
        self._junction(fixtures)
        with self.assertRaisesRegex(ValueError, "Linked fixtures: "):
            recipe_identity(self.workspaces, FIRST)

    def test_file_of_a_tool(self):
        folder = self.originals[0] / "outputs"
        (folder / "more").mkdir(parents=True)
        (folder / "more" / "a.md").write_text("Text", encoding="utf-8")
        found = _output_file(self.originals[0], "outputs/more/a.md")
        self.assertEqual(found, folder / "more" / "a.md")
        self._junction(folder / "more")
        self.assertIsNone(
            _output_file(self.originals[0], "outputs/more/a.md"))

    def test_nothing_is_deleted_through_a_junction(self):
        linked = self._junction(self.originals[0])
        self.recipe(FIRST)
        with redirect_stdout(StringIO()):
            with self.assertRaisesRegex(ValueError, "A link is not removed"):
                clear_originals(self.suite, delete=True)
        self.assertTrue(linked.is_dir())


if __name__ == "__main__":
    unittest.main()
