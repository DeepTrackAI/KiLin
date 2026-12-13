"""Verify the installed Windows runtime with isolated Python imports.

Run with the installed runtime's Python and ``-I``. The source checkout
provides only the release manifest, not importable KíLín modules. No model
is loaded and no graphical application is started.

"""

from __future__ import annotations

from importlib import metadata
from pathlib import Path
import sys
import tomllib


def check_runtime(runtime: Path, manifest: Path) -> None:
    """Verify runtime origin, release identity and GUI/backend imports.

    Parameters
    ----------
    runtime : pathlib.Path
        Expected installed virtual environment.
    manifest : pathlib.Path
        Source manifest of the installer build.

    Raises
    ------
    AssertionError
        If isolation, runtime paths or release identities disagree.

    """

    if not sys.flags.isolated:
        raise AssertionError("Run the installed Python with -I")
    runtime = runtime.resolve()
    if Path(sys.prefix).resolve() != runtime:
        raise AssertionError(f"Unexpected Python runtime: {sys.prefix}")
    with manifest.open("rb") as stream:
        expected = tomllib.load(stream)["project"]["version"]

    import kilin

    distribution = metadata.distribution("kilin")
    package = Path(kilin.__file__).resolve()
    installed = Path(distribution.locate_file("kilin/__init__.py")).resolve()
    distribution_root = Path(distribution.locate_file("")).resolve()
    if (
        not package.is_relative_to(runtime)
        or package != installed
        or not distribution_root.is_relative_to(runtime)
    ):
        raise AssertionError(
            f"KíLín import is outside its runtime: {package}"
        )
    if kilin.__version__ != expected or distribution.version != expected:
        raise AssertionError(
            f"Version mismatch: application={kilin.__version__!r}, "
            f"distribution={distribution.version!r}, manifest={expected!r}"
        )

    import cv2
    import onnxruntime
    import pypdfium2
    import PySide6
    import rapidocr
    import torch
    import transformers

    for module in (cv2, onnxruntime, pypdfium2, PySide6, rapidocr,
                   torch, transformers):
        origin = Path(module.__file__).resolve()
        if not origin.is_relative_to(runtime):
            raise AssertionError(f"{module.__name__} imported from {origin}")
    print(f"Verified installed KíLín {expected}; torch {torch.__version__}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python -I check_windows_runtime.py "
                         "RUNTIME MANIFEST")
    check_runtime(Path(sys.argv[1]), Path(sys.argv[2]))
