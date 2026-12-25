"""Keep system tests apart from the user's own settings and plugins.

A run must not depend on what the person who starts it has set in KíLín or
installed there. Each process that records or replays experiments therefore
gets an empty settings file and a plugin store of its own, in a temporary
folder. The models and their cache are shared, and so is the folder with the
workspaces, so that KíLín can open them afterwards.

Key Features
------------
- One call per process, before KíLín uses any setting or plugin.
- The external plugins that a suite tests are installed in the private store.
- The user's own settings and plugins are neither read nor changed.

Module Structure
----------------
- ``configure_environment``

    Use private settings and plugins in this process.

- ``runtime_inventory``

    What this process runs: versions, sources, platform and default settings.

Notes
-----
KíLín reads its plugins once per process. If that has happened already, the
notebook kernel has to be restarted.

Examples
--------
>>> from kilin.system_testing.isolation import configure_environment
>>> # configure_environment("workspaces")

"""

from __future__ import annotations

import atexit
from collections.abc import Iterable
import os
from pathlib import Path
import platform
import subprocess
import sys
from tempfile import TemporaryDirectory
from typing import Final

from kilin.plugins._lifecycle import _end_runtime
from kilin.plugins._paths import _runtime_directory

from .source_identity import git_source, kilin_source

__all__ = ["configure_environment", "runtime_inventory"]

# A new process stages the plugins; the catalog of this one then has them.
_INSTALL: Final[str] = """
from pathlib import Path
from shutil import copytree, ignore_patterns
import sys
from tempfile import TemporaryDirectory
from kilin import plugins

for name in sys.argv[1:]:
    path = Path(name)
    if not path.is_dir():
        plugins.install_project_type(path)
        continue
    with TemporaryDirectory() as folder:
        # A file that the Finder leaves there would change the fingerprint.
        copy = copytree(path, Path(folder) / path.name, symlinks=True,
                        ignore=ignore_patterns("__pycache__", ".DS_Store",
                                               "._*"))
        plugins.install_tool(copy, trusted=True)
"""

# The folder lives as long as this process, with what it was made for.
_folder: TemporaryDirectory | None = None
_configured: tuple[Path, tuple[Path, ...], dict[str, str]] | None = None


def configure_environment(
    workspaces: str | Path, *, plugins: Iterable[str | Path] = (),
) -> None:
    """Use private settings and plugins from now on in this process.

    Parameters
    ----------
    workspaces: str | pathlib.Path
        Folder with the workspaces of the suite.
    plugins: Iterable[str | pathlib.Path], optional
        External plugins that the experiments need: folders of tools and JSON
        files of project types. Their code is trusted and will be executed.
        Defaults to none.

    Raises
    ------
    ValueError
        If the folder of the workspaces does not exist.
    RuntimeError
        If this process uses other settings or plugins already, or if a
        plugin cannot be installed.

    """

    global _configured, _folder

    workspaces = Path(workspaces).resolve()
    if not workspaces.is_dir():
        raise ValueError(f"No folder with workspaces: {workspaces}")
    plugins = tuple(Path(path).resolve() for path in plugins)
    if _configured is not None:
        if _configured[:2] != (workspaces, plugins) or any(
                os.environ.get(name) != value
                for name, value in _configured[2].items()):
            raise RuntimeError("Restart the kernel to test with other "
                               "settings or plugins.")
        return
    if _runtime_directory.cache_info().currsize:
        raise RuntimeError("Restart the kernel: KíLín has read the plugins "
                           "of this computer already.")
    _folder = TemporaryDirectory(
        prefix="kilin-system-tests-", ignore_cleanup_errors=True,
    )
    atexit.register(_remove_folder)
    private = Path(_folder.name).resolve()
    variables = {
        "KILIN_PREFERENCES_FILE": str(private / "preferences.json"),
        "KILIN_PLUGINS_DIR": str(private / "plugins"),
        "KILIN_WORKSPACES_DIR": str(workspaces),
    }
    if plugins:
        _install(plugins, {**os.environ, **variables})
    os.environ.update(variables)
    _configured = workspaces, plugins, variables
    # From here on, a change of the code on disk is noticed.
    kilin_source()


def _remove_folder() -> None:
    """Remove the private folder at the end of the process.

    Notes
    -----
    The folder would go by itself, but not on Windows: this process still has
    a file open there, which tells others that it uses the plugins.

    """

    _end_runtime()
    if _folder is not None:
        _folder.cleanup()


def _install(plugins: tuple[Path, ...], environment: dict[str, str]) -> None:
    """Install plugins in the private store.

    Parameters
    ----------
    plugins: tuple[pathlib.Path, ...]
        Folders of tools and files of project types.
    environment: dict[str, str]
        Variables of the process that installs them.

    Raises
    ------
    RuntimeError
        If KíLín refuses one of them.

    """

    # The process has to import the same KíLín as this one.
    checkout = str(Path(__file__).resolve().parents[2])
    path = os.pathsep.join(filter(None, (
        checkout, environment.get("PYTHONPATH"))))
    result = subprocess.run(
        [sys.executable, "-c", _INSTALL, *map(str, plugins)],
        env={**environment, "PYTHONPATH": path}, capture_output=True,
        text=True, check=False,
    )
    if result.returncode:
        reason = result.stderr.strip().rpartition("\n")[2]
        raise RuntimeError(f"The plugins could not be installed: {reason}")


def runtime_inventory(root: str | Path) -> dict:
    """Describe what this process runs.

    Parameters
    ----------
    root: str | pathlib.Path
        Folder of the suite.

    Returns
    -------
    dict
        ``versions`` of KíLín and its plugins, ``kilin_source`` and
        ``suite_source``, the ``python`` version, the ``platform`` and the
        default settings of new projects as ``preferences``.

    Raises
    ------
    RuntimeError
        If ``configure_environment`` was not called before.

    """

    if _configured is None or any(
            os.environ.get(name) != value
            for name, value in _configured[2].items()):
        raise RuntimeError("Call configure_environment first.")
    import kilin
    from kilin.gui.preferences import app_defaults

    return {
        "versions": kilin.version_info(),
        "kilin_source": kilin_source(),
        "suite_source": git_source(root),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "preferences": app_defaults(),
    }
