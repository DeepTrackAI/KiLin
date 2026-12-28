"""Read and save the models, router and search depth of a project.

Exercise real core-created projects and application preferences without
loading models, invoking Qt, or mutating packaged defaults.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from kilin.gui import model_settings, preferences
from kilin.project import initialize_project, open_project
from kilin.runtime import BACKEND_MLX, BACKEND_TORCH


class TestProjectModelSettings(unittest.TestCase):
    """Begin with the preferences, and keep what is saved."""

    def setUp(self) -> None:
        """Isolate preferences and projects from the user's filesystem."""

        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        override = patch.dict("os.environ", {
            "KILIN_PREFERENCES_FILE": str(self.root / "preferences.json"),
        })
        override.start()
        self.addCleanup(override.stop)

    def test_first_settings_are_those_of_the_preferences(self) -> None:
        """Read them without saving, and save them once."""

        levels = preferences.default_effort_levels(BACKEND_MLX)
        levels[0] = {"name": "Preferred", "model": "example/preferred"}
        preferred = preferences.write_defaults({
            "effort_levels": {BACKEND_MLX: levels},
            "search_depth": [1, 2, 3, 4, 5],
            "router_models": {BACKEND_MLX: "example/router"},
        })
        project = self.root / "project"
        project.mkdir()
        profile = initialize_project(project, "code").profile
        path = project / "profile.ini"
        before = path.read_bytes()
        for backend in (BACKEND_MLX, BACKEND_TORCH):
            self.assertEqual(
                model_settings.read_effort_levels(project, backend),
                preferred["effort_levels"][backend])
        self.assertEqual(model_settings.read_search_depth(project),
                         preferred["search_depth"])
        self.assertEqual(path.read_bytes(), before)
        self.assertTrue(model_settings.save_project_settings(project))
        self.assertEqual(open_project(project).profile, profile)
        self._assert_saved_settings(project, preferred)
        saved = path.read_bytes()
        self.assertFalse(model_settings.save_project_settings(project))
        self.assertEqual(path.read_bytes(), saved)

    def test_saved_settings_precede_defaults_and_partial_initialization(self):
        """Initialize missing settings without replacing explicit choices."""

        project = self.root / "partial"
        project.mkdir()
        initialize_project(project, "code")
        levels = preferences.default_effort_levels(BACKEND_MLX)
        levels[0] = {"name": "Saved", "model": "example/saved"}
        model_settings.write_effort_levels(project, BACKEND_MLX, levels)
        model_settings.write_router_model(project, BACKEND_TORCH,
                                          "example/saved-router")
        model_settings.write_search_depth(project, [6, 7, 8, 9, 10])
        effective = preferences.write_defaults({
            "search_depth": [1] * 5,
            "router_models": {BACKEND_MLX: "example/initial-router"},
        })
        effective["effort_levels"][BACKEND_MLX] = levels
        effective["router_models"][BACKEND_TORCH] = "example/saved-router"
        effective["search_depth"] = [6, 7, 8, 9, 10]
        self.assertTrue(model_settings.save_project_settings(project))
        self._assert_saved_settings(project, effective)
        before = (project / "profile.ini").read_bytes()
        new_levels = preferences.default_effort_levels(BACKEND_MLX)
        new_levels[0] = {"name": "New", "model": "example/new"}
        preferences.write_defaults({
            "search_depth": [2] * 5,
            "router_models": {BACKEND_MLX: "example/new-router"},
            "effort_levels": {BACKEND_MLX: new_levels},
        })
        self.assertFalse(model_settings.save_project_settings(project))
        self._assert_saved_settings(project, effective)
        self.assertEqual((project / "profile.ini").read_bytes(), before)

    def test_invalid_saved_settings_do_not_initialize_other_fields(self):
        """Reject malformed present values before writing missing values."""

        for index, section in enumerate((
            "[effort.torch]\nlevel1 = Broken | example/model\n",
            "[router]\ntorch =\n",
            "[search]\ndepth = 1, 2, 3, 4, 0\n",
        )):
            with self.subTest(section=section):
                project = self.root / str(index)
                project.mkdir()
                initialize_project(project, "code")
                path = project / "profile.ini"
                with path.open("a", encoding="utf-8") as stream:
                    stream.write("\n" + section)
                before = path.read_bytes()
                with self.assertRaises(ValueError):
                    model_settings.save_project_settings(project)
                self.assertEqual(path.read_bytes(), before)

    def _assert_saved_settings(self, project, expected):
        """Compare the saved model and search configuration to its owner."""

        for backend in (BACKEND_MLX, BACKEND_TORCH):
            self.assertEqual(
                model_settings.read_effort_levels(project, backend),
                expected["effort_levels"][backend],
            )
            self.assertEqual(
                model_settings.read_router_model(project, backend),
                expected["router_models"][backend],
            )
        self.assertEqual(model_settings.read_search_depth(project),
                         expected["search_depth"])


if __name__ == "__main__":
    unittest.main()
