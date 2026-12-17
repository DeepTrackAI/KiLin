"""Exercise isolated Windows runtime verification without native packages.

A temporary virtual environment contains only minimal module and metadata
fixtures. Tests execute the actual checker as an isolated subprocess.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import unittest
import venv


ROOT = Path(__file__).resolve().parents[2]
CHECKER = ROOT / "tests/setup/check_windows_runtime.py"


class TestWindowsRuntime(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.runtime = self.root / "runtime"
        venv.EnvBuilder(with_pip=False).create(self.runtime)
        self.python = self.runtime / (
            "Scripts/python.exe" if os.name == "nt" else "bin/python"
        )
        site = subprocess.check_output(
            [str(self.python), "-I", "-c",
             "import sysconfig; print(sysconfig.get_path('purelib'))"],
            text=True, timeout=15,
        ).strip()
        self.site = Path(site)
        self.manifest = self.root / "pyproject.toml"
        self.manifest.write_text('[project]\nversion = "0.1.0b2"\n',
                                 encoding="utf-8")
        self.package = self.site / "kilin"
        self.package.mkdir()
        self.module = self.package / "__init__.py"
        self.module.write_text('__version__ = "0.1.0b2"\n', encoding="utf-8")
        self.info = self.site / "kilin-0.1.0b2.dist-info"
        self.info.mkdir()
        self.metadata = self.info / "METADATA"
        self.metadata.write_text("Name: kilin\nVersion: 0.1.0b2\n",
                                 encoding="utf-8")
        for name in ("cv2", "onnxruntime", "pypdfium2", "PySide6",
                     "rapidocr", "torch", "transformers"):
            (self.site / f"{name}.py").write_text(
                '__version__ = "test"\n', encoding="utf-8",
            )
        self.checkout = self.root / "checkout"
        self.checkout.mkdir()
        (self.checkout / "kilin.py").write_text(
            'raise RuntimeError("checkout imported")\n', encoding="utf-8",
        )

    def _run(self, isolated=True, runtime=None):
        return subprocess.run(
            [str(self.python), "-X", "utf8", *(["-I"] if isolated else []),
             str(CHECKER), str(runtime or self.runtime), str(self.manifest)],
            cwd=self.checkout,
            env={**os.environ, "PYTHONPATH": str(self.checkout)},
            capture_output=True, text=True, encoding="utf-8",
            check=False, timeout=20,
        )

    def test_isolated_import_ignores_checkout_and_pythonpath(self):
        result = self._run()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn("Verified installed KíLín 0.1.0b2", result.stdout)
        result = self._run(isolated=False)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("with -I", result.stderr)

    def test_checks_actual_runtime_and_both_versions(self):
        result = self._run(runtime=self.root)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Unexpected Python runtime", result.stderr)
        self.module.write_text('__version__ = "0.1.0b1"\n', encoding="utf-8")
        result = self._run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("Version mismatch", result.stderr)
        # Avoid a same-size, same-timestamp cached module after mutation.
        self.module.write_text('__version__ = "0.1.0b2"\n\n',
                               encoding="utf-8")
        self.metadata.write_text("Name: kilin\nVersion: 0.1.0b1\n",
                                 encoding="utf-8")
        result = self._run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("distribution='0.1.0b1'", result.stderr)

    def test_external_import_and_missing_backend_rejected(self):
        (self.checkout / "kilin.py").write_text(
            '__version__ = "0.1.0b2"\n', encoding="utf-8",
        )
        customize = self.site / "probe.pth"
        customize.write_text(
            f"import sys; sys.path.insert(0, {str(self.checkout)!r})\n",
            encoding="utf-8",
        )
        result = self._run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("outside its runtime", result.stderr)
        customize.unlink()
        (self.site / "torch.py").unlink()
        result = self._run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No module named 'torch'", result.stderr)

    def test_missing_ocr_runtime_rejected(self):
        """A normal application install must contain the OCR runtime."""
        (self.site / "pypdfium2.py").unlink()
        result = self._run()
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("No module named 'pypdfium2'", result.stderr)
