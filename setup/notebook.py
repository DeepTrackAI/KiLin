"""Prepare the KíLín development environment for tutorial notebooks.

This auxiliary repository module prepares notebooks that run from the KíLín
source tree. It is intended for tutorials and development workflows and is not
part of the released ``kilin`` package.

The main entry point locates the KíLín repository, makes the source tree
importable, verifies that the notebook uses the project's virtual environment,
and adds missing declared dependencies. ``uv`` removes no package here, so the
environment keeps the desktop app and whatever else was added to it.
The helper functions implement repository discovery, interpreter validation,
the choice of the computation backend, and environment synchronization.

Key Features
------------
- **Repository discovery**

    Find the nearest parent directory containing both ``pyproject.toml`` and
    the ``kilin`` source directory.

- **Kernel validation**

    Verify that the active notebook kernel runs in the repository's ``.venv``
    environment.

- **Dependency checks**

    Check common tutorial dependencies and those of the computation backend of
    this computer: MLX on native Apple Silicon systems, PyTorch elsewhere.

- **Environment repair**

    Prefer ``uv sync --inexact``, and otherwise fall back to the repository
    setup script for the current platform, which also installs ``uv``.

Module Structure
----------------
Functions:

- ``prepare_notebook(start=None) -> pathlib.Path``

    Prepare a tutorial notebook environment and return the repository root.

Private helpers:

- ``_project_root(start) -> pathlib.Path``

    Locate the KíLín repository root.

- ``_project_python(root) -> pathlib.Path``

    Return the expected virtual-environment Python executable.

- ``_same_python(expected) -> bool``

    Check whether the active kernel runs in the project environment.

- ``_backend_extra() -> str``

    Return the extra with the computation backend of this computer.

- ``_required_modules() -> tuple[str, ...]``

    Return the tutorial modules required on the current platform.

- ``_missing_modules() -> tuple[str, ...]``

    Return required modules that cannot be imported by the active kernel.

- ``_find_uv() -> str | None``

    Return the executable of ``uv``, also if it is not on the kernel's path.

- ``_sync_environment(root) -> None``

    Add missing packages through ``uv`` or a setup script.

Examples
--------
At the start of a notebook, with the root of the KíLín repository in
``sys.path``::

    from setup.notebook import prepare_notebook

    root = prepare_notebook()

"""

from __future__ import annotations

from importlib import invalidate_caches
from importlib.util import find_spec
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys

_COMMON_MODULES = (
    "huggingface_hub",
    "pdfminer",
    "pypdf",
)

_BACKEND_MODULES = {
    "mlx": ("mlx", "mlx_embeddings", "mlx_lm"),
    "torch": ("torch", "transformers"),
}


def prepare_notebook(start: str | Path | None = None) -> Path:
    """Check or repair the environment used by one tutorial.

    Parameters
    ----------
    start: str | pathlib.Path | None, optional
        Directory at or below the KíLín root. The current directory is used
        when this value is omitted.

    Returns
    -------
    pathlib.Path
        KíLín repository root.

    Raises
    ------
    RuntimeError
        If the repository cannot be found, the active notebook kernel is not
        the project interpreter, or required packages remain unavailable.
    subprocess.CalledProcessError
        If an environment synchronization command fails.

    """

    root = _project_root(Path.cwd() if start is None else Path(start))
    root_text = str(root)
    if root_text not in sys.path:
        sys.path.insert(0, root_text)

    expected_python = _project_python(root)
    if not _same_python(expected_python):
        _sync_environment(root)
        raise RuntimeError(
            "KíLín is ready, but this notebook uses another Python. "
            f"Select this kernel and rerun the cell: {expected_python}"
        )

    missing = _missing_modules()
    if missing:
        print("Repairing missing packages with uv:", ", ".join(missing))
        _sync_environment(root)
        invalidate_caches()
        missing = _missing_modules()

    if missing:
        names = ", ".join(missing)
        raise RuntimeError(
            f"Packages are still missing after uv sync: {names}"
        )

    print(f"KíLín environment ready: {sys.executable}")
    return root


def _project_root(start: Path) -> Path:
    """Find the KíLín repository root above a starting path.

    Parameters
    ----------
    start: pathlib.Path
        Directory at or below the KíLín repository root.

    Returns
    -------
    pathlib.Path
        Nearest parent containing ``pyproject.toml`` and ``kilin``.

    Raises
    ------
    RuntimeError
        If no KíLín repository root can be found.

    """

    candidate = start.expanduser().resolve()
    for directory in (candidate, *candidate.parents):
        if (directory / "pyproject.toml").is_file() and (
            directory / "kilin"
        ).is_dir():
            return directory

    raise RuntimeError(
        "You need to open notebook from inside the KíLín project. "
        f"The current directory is {candidate}."
    )


def _project_python(root: Path) -> Path:
    """Return the expected Python executable for the project environment.

    Parameters
    ----------
    root: pathlib.Path
        KíLín repository root.

    Returns
    -------
    pathlib.Path
        Python executable inside the repository's ``.venv`` directory.

    """

    if platform.system() == "Windows":
        return root / ".venv/Scripts/python.exe"

    return root / ".venv/bin/python"


def _same_python(expected: Path) -> bool:
    """Check whether the notebook uses the project environment.

    Parameters
    ----------
    expected: pathlib.Path
        Expected Python executable in the project environment.

    Returns
    -------
    bool
        ``True`` if the expected executable exists and the kernel runs in its
        environment.

    Notes
    -----
    The executables themselves do not tell environments apart: those of several
    projects are often links to the same Python.

    """

    return (
        expected.exists()
        and expected.parents[1].resolve() == Path(sys.prefix).resolve()
    )


def _backend_extra() -> str:
    """Return the extra with the computation backend of this computer.

    Returns
    -------
    str
        ``mlx`` on Apple Silicon and ``torch`` elsewhere.

    """

    is_apple_silicon = (
        platform.system() == "Darwin" and platform.machine().lower() == "arm64"
    )
    return "mlx" if is_apple_silicon else "torch"


def _required_modules() -> tuple[str, ...]:
    """Return tutorial modules required on the current platform.

    Returns
    -------
    tuple[str, ...]
        Common tutorial modules and those of this computer's backend.

    """

    return _COMMON_MODULES + _BACKEND_MODULES[_backend_extra()]


def _missing_modules() -> tuple[str, ...]:
    """Return required modules that the current kernel cannot import.

    Returns
    -------
    tuple[str, ...]
        Names of required modules for which no import specification is found.

    """

    return tuple(
        name for name in _required_modules() if find_spec(name) is None
    )


def _find_uv() -> str | None:
    """Return the executable of ``uv``, also if it is not on the path.

    Returns
    -------
    str | None
        Path of the executable, or None if ``uv`` is not installed.

    Notes
    -----
    A kernel that an editor starts can have a shorter path than a terminal. The
    folder is the one in which the setup scripts install ``uv``.

    """

    folder = os.environ.get("UV_INSTALL_DIR") or Path.home() / ".local/bin"
    return shutil.which("uv") or shutil.which("uv", path=str(folder))


def _sync_environment(root: Path) -> None:
    """Add missing packages to the KíLín development environment.

    ``uv sync`` is preferred when ``uv`` is available. It installs the locked
    versions with the backend of this computer, and removes nothing. Otherwise,
    the repository's platform-specific setup script is used.

    Parameters
    ----------
    root: pathlib.Path
        KíLín repository root in which to run the synchronization command.

    Raises
    ------
    subprocess.CalledProcessError
        If the synchronization command exits with a nonzero status.

    """

    uv_command = _find_uv()
    if uv_command is not None:
        command = [
            uv_command, "sync", "--inexact", "--extra", _backend_extra(),
        ]
    elif platform.system() == "Windows":
        command = [
            "powershell",
            "-NoProfile",
            "-ExecutionPolicy",
            "Bypass",
            "-File",
            str(root / "setup/setup.ps1"),
        ]
    else:
        command = ["/bin/sh", str(root / "setup/setup.sh")]

    subprocess.run(command, cwd=root, check=True)
