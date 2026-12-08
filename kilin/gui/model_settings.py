"""Keep GUI effort and search settings alongside core router settings.

Each backend has five effort levels; a level has a display name and the
chat model it answers with. Search depth is a separate vector of five
steps, each the number of passages retrieved for an answer. The composer
picks an effort level and a search-depth step independently. The router
model is selected by the core ``kilin.model_settings`` module; this module
re-exports its project-level read/write functions.

Every project keeps all its settings, changed or not, in its own
``profile.ini``, next to the core settings, so it resumes exactly as it was
set up even when ``kilin/gui/defaults.json`` changes later:

.. code-block:: ini

    [effort.mlx]
    level1 = Light | Qwen/Qwen3-0.6B-MLX-4bit
    ...
    level5 = Deep | Qwen/Qwen3-14B-MLX-4bit

    [search]
    depth = 5, 5, 10, 10, 15

    [router]
    mlx = Qwen/Qwen3-4B-MLX-4bit
    torch = Qwen/Qwen3-4B

``save_project_settings`` initializes genuinely missing settings when a
project is created or first activated in the GUI, from the effective
application preferences. Historical sidecars are ignored and retained.

GUI effort and search defaults live in ``kilin.gui.preferences``. Router
model validation, persistence, and packaged defaults live in KíLín core.
The GUI supplies its application preference only when a project has no
saved router choice.

Key Features
------------

- **Project-local settings**

    Read and update effort levels and search-depth steps in the project's
    ``profile.ini``. Router read/write functions are imported from core.

- **Current initialization**

    Fill absent settings from current defaults without replacing saved
    values or reading historical sidecars.

Module Structure
----------------

- ``read_effort_levels``, ``write_effort_levels``

    Read and write the five backend-specific effort levels.

- ``read_search_depth``, ``write_search_depth``

    Read and write the five retrieval-depth steps.

- ``read_router_model``, ``write_router_model``

    Re-export the core project-router configuration operations.

- ``save_project_settings``

    Initialize missing settings without overriding saved values.

Examples
--------
>>> from kilin.gui.model_settings import read_search_depth
>>> len(read_search_depth(None))
5

"""

from configparser import ConfigParser
from io import StringIO
from pathlib import Path

from kilin.atomic_writes import atomic_write_text
from kilin.gui.preferences import (
    LEVEL_COUNT,
    MAX_LEVEL_NAME,
    MAX_SEARCH_DEPTH,
    default_effort_levels,
    default_router_model,
    default_search_depth,
    validate_effort_levels,
    validate_search_depth,
)
from kilin.model_settings import read_router_model, write_router_model
from kilin.runtime import BACKEND_MLX, BACKEND_TORCH

__all__ = [
    "DEFAULT_LEVEL",
    "LEVEL_COUNT",
    "MAX_LEVEL_NAME",
    "MAX_SEARCH_DEPTH",
    "PROFILE_FILE",
    "read_effort_levels",
    "read_router_model",
    "read_search_depth",
    "save_project_settings",
    "write_effort_levels",
    "write_router_model",
    "write_search_depth",
]

# The project's settings file, shared with the core library.
PROFILE_FILE = "profile.ini"
# The level whose model is also the project's default chat model.
DEFAULT_LEVEL = 2
# Sections and keys in profile.ini.
_EFFORT_SECTION = "effort.{backend}"
_SEARCH_SECTION = "search"
_ROUTER_SECTION = "router"
_SEPARATOR = " | "


def read_effort_levels(
    root: Path | None, backend: str
) -> list[dict[str, object]]:
    """Return a project's levels for one backend.

    Parameters
    ----------
    root: pathlib.Path | None
        Project workspace, or None for a project not created yet.
    backend: str
        Computation backend whose levels are wanted.

    Returns
    -------
    list[dict[str, object]]
        Five ``{"name", "model"}`` levels from ``profile.ini``; for a
        project that has not saved them yet, from current application
        preferences.

    """

    if root is None:
        return default_effort_levels(backend)
    profile = _read(root)
    section = _EFFORT_SECTION.format(backend=backend)
    if profile.has_section(section):
        levels = []
        for index in range(1, LEVEL_COUNT + 1):
            name, _, model = profile.get(
                section, f"level{index}", fallback=""
            ).partition(_SEPARATOR.strip())
            levels.append({"name": name.strip(), "model": model.strip()})
        return validate_effort_levels(levels)
    return default_effort_levels(backend)


def write_effort_levels(
    root: Path, backend: str, levels: list[dict[str, object]]
) -> None:
    """Save a project's levels for one backend in ``profile.ini``.

    Parameters
    ----------
    root: pathlib.Path
        Project workspace.
    backend: str
        Computation backend the levels belong to.
    levels: list[dict[str, object]]
        Five levels to validate and save. A name may not contain ``|``.

    Raises
    ------
    ValueError
        If a level is invalid or a name contains the separator ``|``.

    """

    levels = validate_effort_levels(levels)
    profile = _read(root)
    section = _EFFORT_SECTION.format(backend=backend)
    if not profile.has_section(section):
        profile.add_section(section)
    for index, level in enumerate(levels, start=1):
        profile.set(
            section,
            f"level{index}",
            f"{level['name']}{_SEPARATOR}{level['model']}",
        )
    _write(root, profile)


def read_search_depth(root: Path | None) -> list[int]:
    """Return a project's search-depth steps.

    Parameters
    ----------
    root: pathlib.Path | None
        Project workspace, or None for a project not created yet.

    Returns
    -------
    list[int]
        Five steps from ``profile.ini``; for a project that has not saved
        them yet, from current application preferences.

    Raises
    ------
    ValueError
        If saved search-depth values cannot be parsed or validated.

    """

    if root is None:
        return default_search_depth()
    profile = _read(root)
    if profile.has_option(_SEARCH_SECTION, "depth"):
        try:
            steps = [
                int(part)
                for part in profile.get(_SEARCH_SECTION, "depth").split(",")
            ]
        except ValueError as error:
            raise ValueError(
                "Search depth steps must be whole numbers."
            ) from error
        return validate_search_depth(steps)
    return default_search_depth()


def write_search_depth(root: Path, steps: list[int]) -> None:
    """Save a project's search-depth steps in ``profile.ini``.

    Parameters
    ----------
    root: pathlib.Path
        Project workspace.
    steps: list[int]
        Five steps to validate and save.

    """

    steps = validate_search_depth(steps)
    profile = _read(root)
    if not profile.has_section(_SEARCH_SECTION):
        profile.add_section(_SEARCH_SECTION)
    profile.set(_SEARCH_SECTION, "depth", ", ".join(map(str, steps)))
    _write(root, profile)


def save_project_settings(root: Path) -> bool:
    """Write every setting a project's ``profile.ini`` does not keep yet.

    Parameters
    ----------
    root: pathlib.Path
        Project workspace.

    Returns
    -------
    bool
        Whether missing settings were written. Saved values are never
        changed; missing ones come from current application preferences.
        A core-created project may legitimately lack GUI settings.

    Raises
    ------
    ValueError
        If a current saved setting or a required default is invalid.

    Notes
    -----
    Validate current values and the defaults needed for initialization
    before writing any missing settings. Historical sidecars are neither
    read nor removed. A fully initialized profile is not rewritten.

    """

    profile = _read(root)
    pending_levels = {}
    pending_routers = {}
    # Read current settings first, so invalid settings cannot trigger a
    # partial initialization of other missing settings.
    for backend in (BACKEND_MLX, BACKEND_TORCH):
        levels = read_effort_levels(root, backend)
        if not profile.has_section(_EFFORT_SECTION.format(backend=backend)):
            pending_levels[backend] = levels
        if profile.has_option(_ROUTER_SECTION, backend):
            read_router_model(root, backend)
        else:
            pending_routers[backend] = read_router_model(
                root, backend, default_model=default_router_model(backend),
            )
    depth = read_search_depth(root)
    pending_depth = not profile.has_option(_SEARCH_SECTION, "depth")
    # Preserve the profile section order used during initialization.
    for backend in (BACKEND_MLX, BACKEND_TORCH):
        if backend in pending_levels:
            write_effort_levels(root, backend, pending_levels[backend])
        if backend in pending_routers:
            write_router_model(root, backend, pending_routers[backend])
    if pending_depth:
        write_search_depth(root, depth)
    return bool(pending_levels or pending_routers or pending_depth)


def _read(root: Path) -> ConfigParser:
    # No interpolation: model IDs and level names are taken literally.
    """Read the project profile without interpolating its values.

    Parameters
    ----------
    root: Path
        Directory holding the project profile.

    Returns
    -------
    ConfigParser
        Parser loaded from the current project profile.

    """

    profile = ConfigParser(interpolation=None)
    profile.read(Path(root) / PROFILE_FILE, encoding="utf-8")
    return profile


def _write(root: Path, profile: ConfigParser) -> None:
    """Write the project profile using an atomic replacement.

    Parameters
    ----------
    root: Path
        Project or workspace root directory.
    profile: ConfigParser
        Profile contents to write to disk.

    """

    path = Path(root) / PROFILE_FILE
    stream = StringIO()
    profile.write(stream)
    atomic_write_text(path, stream.getvalue())
