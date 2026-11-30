"""Launch KíLín or inspect its versions from the command line.

``main`` parses GUI, backend and version-reporting options. Without a
selected command it prints help.
Before a GUI launch it checks for the requested dependency modules and may
run ``uv sync`` in a development checkout to install missing extras. This
preparation may modify the environment and require network access.

``uv run`` synchronizes its environment by default; ``uv run --no-sync``
skips only that initial uv-managed synchronization. The KíLín launcher may
still synchronize missing GUI dependencies itself. To launch a preinstalled
GUI without either synchronization step, use
``uv run --no-sync python -m kilin.gui``.

The backend argument selects which dependency extra is checked or installed.
It is not forwarded to the GUI as a project or model backend setting.

Key Features
------------

- **Explicit GUI launch**

    Defer GUI imports until the caller requests the interface.

- **Environment preparation**

    Check module discoverability and invoke the checkout setup route when
    dependencies are missing.

Module Structure
----------------

- ``main``

    Launch the selected KíLín interface.

Private helpers implement the normalization, validation, and bookkeeping
used by these operations; they are not added to the package-level API.

Examples
--------
>>> import kilin.cli
>>> exit_code = kilin.cli.main([])

A normal GUI launch is ``kilin.cli.main(["--gui"])`` and starts an
interactive application.

From a KíLín checkout, ``uv run kilin --gui`` launches with environment
preparation. ``uv run --no-sync python -m kilin.gui`` requires the GUI
dependencies to have been installed previously.

"""

from __future__ import annotations

from argparse import ArgumentParser
from collections.abc import Sequence
from contextlib import redirect_stdout
import importlib
from importlib.util import find_spec
import json
from pathlib import Path
import platform
import shutil
import subprocess
import sys

from kilin.runtime import (
    BACKEND_AUTO,
    BACKEND_CHOICES,
    BACKEND_MLX,
    BACKEND_TORCH,
    Backend,
    SelectedBackend,
)

__all__ = [
    "main",
]


def _selected_backend(backend: Backend) -> SelectedBackend:
    """Resolve Automatic to the backend used by the local platform.

    Parameters
    ----------
    backend: str
        Requested backend name: auto, mlx, or torch. Auto selects the platform
        default for dependency preparation.

    Returns
    -------
    str
        Requested explicit name, or mlx on Darwin/arm64 (ignoring machine-name
        capitalization) and torch otherwise. This helper does not validate
        package availability.

    """

    if backend != BACKEND_AUTO:
        return backend
    if sys.platform == "darwin" and platform.machine().lower() == "arm64":
        return BACKEND_MLX
    return BACKEND_TORCH


def _ensure_gui_environment(backend: Backend) -> None:
    """Install missing Qt and backend layers into the project environment.

    Parameters
    ----------
    backend: str
        Requested backend name: auto, mlx, or torch. Auto selects the platform
        default for dependency preparation.

    Raises
    ------
    RuntimeError
        If dependency repair is needed but the checkout profile or uv
        executable is unavailable.
    subprocess.CalledProcessError
        If the uv synchronization command fails.

    Notes
    -----
    Discoverability checks do not import or validate the dependencies.
    Successful synchronization can install packages and access the network.

    """

    modules = {
        BACKEND_MLX: ("PySide6", "mlx_embeddings", "mlx_lm"),
        BACKEND_TORCH: ("PySide6", "torch", "transformers"),
    }
    selected = _selected_backend(backend)
    if all(find_spec(module) is not None for module in modules[selected]):
        return

    from kilin.gui._paths import gui_install_command

    uv = shutil.which("uv")
    project = Path(__file__).resolve().parents[1]
    if uv is None or not (project / "pyproject.toml").is_file():
        raise RuntimeError(
            "The GUI dependencies are missing. Install them with: "
            + gui_install_command(selected)
        )

    print(f"Preparing the KíLín GUI ({selected.upper()})…")
    subprocess.run(
        [uv, "sync", "--extra", "gui", "--extra", selected],
        cwd=project,
        check=True,
    )
    importlib.invalidate_caches()


def _print_versions(info: dict) -> None:
    """Display a readable version inventory without re-reading the runtime.

    Parameters
    ----------
    info: dict
        Structured snapshot from ``kilin.version_info()``.

    """

    print(f"KíLín {info['application']['version']}")
    for title, key in (
        ("Compatibility contracts", "contracts"),
        ("Persistent formats", "persistent_formats"),
    ):
        print(f"\n{title}")
        for name, value in info[key].items():
            print(f"  {name}: {value}")
    for title, key in (
        ("Tools", "tools"), ("Project types", "project_types"),
        ("Installed user plugins", "installed"),
        ("Pending plugin changes", "pending"),
    ):
        print(f"\n{title}")
        if not info[key]:
            print("  None")
        for record in info[key]:
            name = record.get("name", record.get("type_id"))
            print(f"  {name}")
            for field, value in record.items():
                if field in ("name", "type_id"):
                    continue
                if value is None:
                    value = "unknown"
                print(f"    {field}: {value}")
    print(f"\nPlugin directory: {info['directory'] or 'unknown'}")
    if info["errors"]:
        print("\nInventory diagnostics")
        for name, error in info["errors"].items():
            print(f"  {name}: {error}")


def main(arguments: Sequence[str] | None = None) -> int:
    """Launch the selected KíLín interface or report versions.

    Parameters
    ----------
    arguments: Sequence[str] | None, optional
        Command-line arguments without the executable name. None reads the real
        command line. Defaults to ``None``.

    Returns
    -------
    int
        Interface exit code, or zero after displaying help or versions.

    Notes
    -----
    The backend choice is used for dependency preparation and is not passed to
    the GUI application. Argument parsing may terminate with SystemExit for
    help or invalid options; GUI startup returns its own exit code.

    """

    parser = ArgumentParser(
        prog="kilin",
        description="Run KíLín locally against your own project.",
    )
    actions = parser.add_mutually_exclusive_group()
    actions.add_argument(
        "--gui",
        action="store_true",
        help="open the desktop interface",
    )
    actions.add_argument(
        "--version",
        action="store_true",
        help="show the application version without discovering plugins",
    )
    actions.add_argument(
        "--versions",
        action="store_true",
        help="show application, plugin and persistent-format versions",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="write the complete --versions inventory as JSON",
    )
    parser.add_argument(
        "--backend",
        choices=BACKEND_CHOICES,
        default=BACKEND_AUTO,
        help="backend to prepare for the desktop interface",
    )
    options = parser.parse_args(arguments)
    if options.json and not options.versions:
        parser.error("--json requires --versions")
    if options.version:
        import kilin

        print(f"KíLín {kilin.__version__}")
        return 0
    if options.versions:
        import kilin

        # A trusted installed plugin can print during ordinary discovery.
        # Keep the machine-readable report separate from such messages.
        with redirect_stdout(sys.stderr):
            info = kilin.version_info()
        if options.json:
            # Escape paths and diagnostics for restrictive stream encodings.
            print(json.dumps(info, ensure_ascii=True, indent=2))
        else:
            _print_versions(info)
        return 0
    if not options.gui:
        parser.print_help()
        return 0

    _ensure_gui_environment(options.backend)

    from kilin.gui.app import main as gui_main

    # Do not forward KíLín's own --gui option to Qt.
    return gui_main([sys.argv[0]])
