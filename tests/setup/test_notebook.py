"""Tests for the tutorial environment preparation."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from setup import notebook


class TestNotebookSetup(unittest.TestCase):
    def setUp(self) -> None:
        # Keep temporary repository paths out of subsequent tests.
        path_patch = patch.object(
            notebook.sys, "path", list(notebook.sys.path)
        )
        path_patch.start()
        self.addCleanup(path_patch.stop)

    def test_project_root(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "kilin").mkdir()
            (root / "pyproject.toml").touch()
            nested = root / "tutorials/examples"
            nested.mkdir(parents=True)

            self.assertEqual(
                notebook._project_root(nested),
                root.resolve(),
            )

    def test_prepare_notebook_when_ready(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "kilin").mkdir()
            (root / "pyproject.toml").touch()

            with patch.object(notebook, "_same_python", return_value=True):
                with patch.object(
                    notebook,
                    "_missing_modules",
                    return_value=(),
                ):
                    actual = notebook.prepare_notebook(root)

            self.assertEqual(actual, root.resolve())

    def test_prepare_notebook_repairs_missing_packages(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "kilin").mkdir()
            (root / "pyproject.toml").touch()

            with patch.object(notebook, "_same_python", return_value=True):
                with patch.object(
                    notebook,
                    "_missing_modules",
                    side_effect=[("mlx_embeddings",), ()],
                ):
                    with patch.object(
                        notebook,
                        "_sync_environment",
                    ) as sync:
                        notebook.prepare_notebook(root)

            sync.assert_called_once_with(root.resolve())

    def test_wrong_kernel_is_repaired_then_reported(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "kilin").mkdir()
            (root / "pyproject.toml").touch()

            with patch.object(notebook, "_same_python", return_value=False):
                with patch.object(
                    notebook,
                    "_sync_environment",
                ) as sync:
                    with self.assertRaisesRegex(RuntimeError, "Select"):
                        notebook.prepare_notebook(root)

            sync.assert_called_once_with(root.resolve())

    def test_project_root_rejects_missing_repository(self) -> None:
        with TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "KíLín project"):
                notebook._project_root(Path(directory))

    def test_project_python_for_both_platforms(self) -> None:
        root = Path("/project")
        with patch.object(notebook.platform, "system", return_value="Windows"):
            self.assertEqual(
                notebook._project_python(root),
                root / ".venv/Scripts/python.exe",
            )
        with patch.object(notebook.platform, "system", return_value="Linux"):
            self.assertEqual(
                notebook._project_python(root),
                root / ".venv/bin/python",
            )

    def test_same_python_compares_environments(self) -> None:
        """Those of several projects can be links to the same Python."""

        with TemporaryDirectory() as directory:
            expected, other = (
                notebook._project_python(Path(directory) / name)
                for name in ("kilin", "other"))
            for python in (expected, other):
                python.parent.mkdir(parents=True)
            other.touch()
            # The path that a kernel reports can contain links.
            prefix = expected.parents[1] / "../.venv"
            with patch.object(notebook.sys, "prefix", str(prefix)):
                self.assertFalse(notebook._same_python(expected))
                expected.touch()
                self.assertTrue(notebook._same_python(expected))
                self.assertFalse(notebook._same_python(other))

    def test_this_computers_backend(self) -> None:
        """One backend is enough, and the other one is large."""

        torch, mlx = ("torch", "transformers"), (
            "mlx", "mlx_embeddings", "mlx_lm")
        for system, machine, modules in (
            ("Darwin", "arm64", mlx), ("Darwin", "x86_64", torch),
            ("Linux", "aarch64", torch), ("Windows", "AMD64", torch),
        ):
            with self.subTest(system=system, machine=machine), patch.object(
                notebook.platform, "system", return_value=system
            ), patch.object(
                notebook.platform, "machine", return_value=machine
            ), patch.object(
                notebook, "_find_uv", return_value="/tools/uv"
            ), patch.object(notebook.subprocess, "run") as run:
                self.assertEqual(notebook._required_modules(), (
                    "huggingface_hub", "pdfminer", "pypdf", *modules))
                notebook._sync_environment(Path("/project"))
                run.assert_called_once_with(
                    ["/tools/uv", "sync", "--inexact", "--extra",
                     "mlx" if modules is mlx else "torch"],
                    cwd=Path("/project"), check=True)

    def test_missing_modules_checks_import_specs(self) -> None:
        with patch.object(
            notebook, "_required_modules", return_value=("a", "b")
        ), patch.object(
            notebook, "find_spec", side_effect=lambda name: (
                None if name == "b" else object()
            )
        ):
            self.assertEqual(notebook._missing_modules(), ("b",))

    def test_missing_packages_after_sync_raise(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "kilin").mkdir()
            (root / "pyproject.toml").touch()
            with patch.object(notebook, "_same_python", return_value=True):
                with patch.object(
                    notebook, "_missing_modules", return_value=("missing",)
                ), patch.object(notebook, "_sync_environment") as sync:
                    with patch.object(notebook, "invalidate_caches") as clear:
                        with self.assertRaisesRegex(
                            RuntimeError, "still missing"
                        ):
                            notebook.prepare_notebook(root)
            sync.assert_called_once_with(root.resolve())
            clear.assert_called_once_with()

    def test_uv_that_is_not_on_the_path(self) -> None:
        """An editor can start a kernel with a shorter path."""

        name = "uv.exe" if os.name == "nt" else "uv"
        with TemporaryDirectory() as directory:
            home = Path(directory)
            standard, chosen = home / ".local/bin", home / "tools"

            def find(path: Path, folder: str = "") -> Path | None:
                with patch.object(
                    notebook.Path, "home", return_value=home
                ), patch.dict(
                    os.environ, PATH=str(path), UV_INSTALL_DIR=folder,
                ):
                    found = notebook._find_uv()
                return None if found is None else Path(found)

            self.assertIsNone(find(home))
            for folder in (standard, chosen):
                folder.mkdir(parents=True)
                (folder / name).touch(mode=0o755)
            self.assertEqual(find(home), standard / name)
            self.assertEqual(find(home, str(chosen)), chosen / name)
            self.assertEqual(find(standard, str(chosen)), standard / name)

    def test_setup_script_fallbacks(self) -> None:
        root = Path("/project")
        choices = (
            (
                "Windows",
                [
                    "powershell", "-NoProfile", "-ExecutionPolicy",
                    "Bypass", "-File", str(root / "setup/setup.ps1"),
                ],
            ),
            ("Linux", ["/bin/sh", str(root / "setup/setup.sh")]),
        )
        for system, command in choices:
            with self.subTest(system=system):
                with patch.object(notebook, "_find_uv", return_value=None):
                    with patch.object(
                        notebook.platform, "system", return_value=system
                    ), patch.object(notebook.subprocess, "run") as run:
                        notebook._sync_environment(root)
                run.assert_called_once_with(
                    command, cwd=root, check=True
                )


if __name__ == "__main__":
    unittest.main()
