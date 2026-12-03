"""Check versioning-policy resources and distributable component histories."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import tomllib
import unittest


ROOT = Path(__file__).resolve().parents[1]


class TestVersioningPolicy(unittest.TestCase):
    """Keep the authoritative policy and independent changelogs available."""

    def test_application_and_contract_changelogs(self):
        """Require the policy and every primary contract history."""

        names = (
            "CHANGELOG.md",
            "docs/versioning.md",
            "docs/PLUGIN_API_CHANGELOG.md",
            "docs/PROJECT_TYPE_SCHEMA_CHANGELOG.md",
            "docs/TRACE_FORMAT_CHANGELOG.md",
        )
        manifest = (ROOT / "MANIFEST.in").read_text(encoding="utf-8")
        for name in names:
            with self.subTest(name=name):
                self.assertTrue((ROOT / name).is_file())
                self.assertIn(f"include {name}", manifest.splitlines())

    def test_bundled_component_changelogs_are_package_data(self):
        """Preserve changelog resources in source and installed packages."""

        with (ROOT / "pyproject.toml").open("rb") as stream:
            manifest = tomllib.load(stream)
        data = manifest["tool"]["setuptools"]["package-data"]
        for readme in sorted((ROOT / "kilin/tools").glob("*/README.md")):
            with self.subTest(tool=readme.parent.name):
                self.assertTrue(readme.with_name("CHANGELOG.md").is_file())
                package = f"kilin.tools.{readme.parent.name}"
                self.assertIn("CHANGELOG.md", data[package])
        for path in sorted((ROOT / "kilin/project_types").glob("*.json")):
            with self.subTest(project_type=path.stem):
                self.assertTrue(path.with_suffix(".CHANGELOG.md").is_file())
        self.assertIn("project_types/*.CHANGELOG.md", data["kilin"])
