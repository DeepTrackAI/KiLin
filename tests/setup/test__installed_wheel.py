"""Exercise the installed-wheel resource and dependency contracts.

Resource failures are tested with independent temporary package trees,
without a packaging backend or a network connection.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
from tempfile import TemporaryDirectory
import tomllib
import unittest
from unittest.mock import patch

from tests.setup import check_installed_wheel as checker


class TestInstalledResources(unittest.TestCase):
    """Detect missing, empty, and stale installed resources."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.source = root / "source"
        self.installed = root / "installed"
        self.name = "tools/example/defaults.json"
        for package in (self.source, self.installed):
            resource = package / self.name
            resource.parent.mkdir(parents=True)
            resource.write_bytes(b'{"value": 1}\n')
        source = patch.object(checker, "SOURCE", self.source)
        source.start()
        self.addCleanup(source.stop)

    def test_matching_resource(self) -> None:
        checker._check_resources(self.installed)

    def test_missing_resource(self) -> None:
        (self.installed / self.name).unlink()
        with self.assertRaisesRegex(AssertionError, "Missing wheel resource"):
            checker._check_resources(self.installed)

    def test_empty_resource(self) -> None:
        (self.installed / self.name).write_bytes(b"")
        with self.assertRaisesRegex(AssertionError, "Empty wheel resource"):
            checker._check_resources(self.installed)

    def test_stale_resource_with_same_length(self) -> None:
        (self.installed / self.name).write_bytes(b'{"value": 2}\n')
        with self.assertRaisesRegex(AssertionError, "differs from source"):
            checker._check_resources(self.installed)

    def test_no_source_resources(self) -> None:
        (self.source / self.name).unlink()
        with self.assertRaisesRegex(AssertionError, "No data files found"):
            checker._check_resources(self.installed)


class TestDependencyGroups(unittest.TestCase):
    """Keep test-only requirements outside the installed core."""

    def test_test_dependencies_are_separate_from_runtime(self) -> None:
        manifest = Path(__file__).resolve().parents[2] / "pyproject.toml"
        with manifest.open("rb") as stream:
            data = tomllib.load(stream)
        test = data["dependency-groups"]["test"]
        self.assertIn("pytest>=8,<11", test)
        self.assertIn("nbformat", test)
        self.assertIn("tzdata==2026.4; sys_platform == 'win32'", test)
        runtime = data["project"]["dependencies"]
        for name in ("pytest", "nbformat", "tzdata"):
            with self.subTest(dependency=name):
                self.assertFalse(any(
                    item.startswith(name) for item in runtime
                ))


if __name__ == "__main__":
    unittest.main()
