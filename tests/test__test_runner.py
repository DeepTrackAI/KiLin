"""Test unittest entry-point preparation and fixture ownership.

Tests invoke the entry point with mocked discovery, so the full suite is
never run recursively. Temporary checkouts protect the source README.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import ast
from importlib.util import resolve_name
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from setup import generate_pypi_readme as readme
from tests import __main__ as runner


class TestReadmePreparation(unittest.TestCase):
    """Distinguish local regeneration from read-only CI checks.

    """

    def test_local_run_regenerates_before_discovery(self) -> None:
        """An outdated description is repaired before tests are loaded.

        """

        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "pyproject.toml").write_text(
                '[project]\nversion = "0.1.0b2"\n', encoding="utf-8"
            )
            (root / "README.md").write_text(
                "# KíLín\n", encoding="utf-8"
            )
            target = root / "README.pypi.md"
            target.write_text("outdated\n", encoding="utf-8")
            expected = readme.render_pypi_readme(
                "# KíLín\n", "0.1.0b2", root
            )

            def discover(**kwargs):
                """Assert regeneration has preceded unittest discovery.

                Parameters
                ----------
                **kwargs : object
                    Discovery arguments passed by the entry point.

                Returns
                -------
                unittest.TestSuite
                    Empty suite that avoids recursive discovery.

                """

                self.assertEqual(target.read_text(encoding="utf-8"),
                                 expected)
                return unittest.TestSuite()

            with (
                patch.dict(os.environ, {"CI": ""}),
                patch.object(readme, "_ROOT", root),
                patch.object(
                    runner.unittest.defaultTestLoader,
                    "discover", side_effect=discover
                ) as loader,
                patch.object(runner.unittest, "TextTestRunner") as tests,
            ):
                result = tests.return_value.run.return_value
                result.wasSuccessful.return_value = True
                self.assertEqual(runner.main(), 0)
                loader.assert_called_once()
                tests.return_value.run.assert_called_once()

            self.assertEqual(target.read_text(encoding="utf-8"), expected)

    def test_ci_run_does_not_regenerate(self) -> None:
        """GitHub Actions must not silently repair generated content.

        """

        with (
            patch.dict(os.environ, {"CI": "true"}),
            patch.object(runner, "generate_pypi_readme") as generate,
            patch.object(
                runner.unittest.defaultTestLoader, "discover",
                return_value=unittest.TestSuite()
            ) as loader,
            patch.object(runner.unittest, "TextTestRunner") as tests,
        ):
            result = tests.return_value.run.return_value
            result.wasSuccessful.return_value = True
            self.assertEqual(runner.main(), 0)
            generate.assert_not_called()
            loader.assert_called_once()

    def test_generation_failure_aborts_before_discovery(self) -> None:
        """Do not run tests after the README generator fails.

        """

        with (
            patch.dict(os.environ, {"CI": "false"}),
            patch.object(runner, "generate_pypi_readme", return_value=1),
            patch.object(
                runner.unittest.defaultTestLoader, "discover"
            ) as loader,
        ):
            self.assertEqual(runner.main(), 1)
            loader.assert_not_called()


class TestFixtureOwnership(unittest.TestCase):
    """Keep shared test infrastructure independent of test discovery."""

    def test_no_imports_from_discoverable_test_modules(self) -> None:
        """Report direct imports of test modules, including relative ones."""

        root = Path(__file__).resolve().parent
        modules = {
            ".".join(path.relative_to(root.parent).with_suffix("").parts)
            for path in root.rglob("test_*.py")
        }
        failures = []
        for path in sorted(root.rglob("*.py")):
            package = ".".join(path.parent.relative_to(root.parent).parts)
            tree = ast.parse(path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = {alias.name for alias in node.names}
                elif isinstance(node, ast.ImportFrom):
                    module = node.module or ""
                    if node.level:
                        module = resolve_name("." * node.level + module,
                                              package)
                    names = {module}
                    names.update(f"{module}.{alias.name}"
                                 for alias in node.names)
                else:
                    continue
                for name in sorted(names & modules):
                    failures.append(
                        f"{path.relative_to(root.parent)}:{node.lineno}: "
                        f"{name}"
                    )
        self.assertEqual(failures, [],
                         "Move shared fixtures to support modules.")


if __name__ == "__main__":
    unittest.main()
