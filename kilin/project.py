"""Create and open project workspaces independently of the GUI.

``QAProject`` groups an existing project directory, its ``profile.ini``
profile, selected source directory, and managed index/log directories.
Creation exclusively reserves a nonexistent or empty destination, prepares
sources and resources, then atomically publishes a new profile without
replacing any existing entry. Opening validates saved configuration without
writing files or creating folders. Resources are installed only for a new
project or by an explicitly requested repair operation.

``prepare_project_workspace`` mirrors selected files from one original
repository into a fresh workspace. ``synchronize_project_workspace`` is the
separate, explicit operation that compares manifests and updates a saved
copy. This is distinct from the cumulative multi-source copying API in
``kilin.workspace``. Neither API provides process or filesystem sandboxing.
Configuration helpers validate settings through the INI reader before writing
the revised profile.

Key Features
------------

- **Typed project records**

    Represent profile settings and resolved workspace paths with dataclasses.

- **Validated profiles**

    Read backend, model, query-format, scan, chunk, retrieval, and generation
    settings. Capture immutable creation provenance independently of the
    editable profile.

- **GUI-independent workspace layout**

    Create shared folders and install selected tool resources in the core.

- **Managed source copy**

    Track and verify selected source and snapshot content using SHA-256.

- **Explicit configuration**

    Update supported profile options while preserving other INI fields.

Module Structure
----------------

- ``project_type_ids`` and ``PROJECT_TYPE_IDS``

    All packaged type IDs in deterministic filename order, not an enum.

- ``ProjectTypeId``

    Open string alias for a registered project-type identifier.

- ``ProjectProfile``

    Settings loaded from one project's profile.ini.

- ``ProjectCreationProvenance``

    Immutable application and project-type identity captured at creation.

- ``QAProject``

    Resolved paths, settings, and creation provenance for one project.

- ``initialize_project``

    Create a new project only in a nonexistent or empty destination.

- ``open_project``

    Validate and open a saved project without filesystem writes.

- ``prepare_project_workspace``

    Mirror one source folder into a managed KíLín workspace.

- ``synchronize_project_workspace``

    Deliberately synchronize a specified existing single-source mirror.

- ``ProjectAlreadyExistsError`` and ``WorkspaceOccupiedError``

    Reject implicit project reuse and occupied creation destinations.

- ``default_project_profile``

    Return the default profile for one registered project type.

- ``configure_project``

    Validate and save settings without changing source ownership.

- ``delete_project``

    Move a project into the ``.deleted`` folder beside it.

Private helpers implement the normalization, validation, and bookkeeping
used by these operations; they are not added to the package-level API.

Examples
--------
Open an existing workspace:

>>> import kilin
>>> project = kilin.open_project("/path/to/workspace")

Access submodule-only configuration helpers through their actual namespace:

>>> import kilin.project
>>> profile = kilin.project.default_project_profile(
...     kilin.PROJECT_TYPE_IDS[0]
... )

"""

from __future__ import annotations

from collections.abc import Mapping
from configparser import ConfigParser
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from io import StringIO
import json
from math import isfinite
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from typing import Callable, Final, Iterator, TYPE_CHECKING, cast

from kilin.atomic_writes import atomic_create_text, atomic_write_text
from kilin._project_creation import (
    ProjectAlreadyExistsError,
    WorkspaceOccupiedError,
    claim_workspace,
    destination_path,
)
from kilin.defaults import (
    load_defaults_section,
    require_default_bool,
    require_default_int,
    require_default_nonnegative_int,
    require_default_number,
)
from kilin.model_defaults import (
    DEFAULT_CHAT_MODEL_MLX,
    DEFAULT_CHAT_MODEL_TORCH,
    DEFAULT_EMBEDDING_MODEL_MLX,
    DEFAULT_EMBEDDING_MODEL_TORCH,
)
from kilin.plugins._versioning import _require_semver
from kilin.project_type import (
    _ID_PATTERN, ProjectTypeId, load_project_types, project_type,
    project_type_catalog,
)
from kilin.project_layout import (
    CORE_PROJECT_FOLDERS,
    ensure_project_folders,
    install_project_resources,
    plan_project_layout,
)
from kilin.query_formats import (
    QUERY_FORMAT_CHOICES,
    QUERY_FORMAT_QWEN3,
    QueryFormat,
)
from kilin.repository import (
    build_repository_manifest,
    compare_repository_manifests,
    normalize_extensions,
    scan_repository,
)
from kilin.runtime import (
    BACKEND_AUTO,
    BACKEND_CHOICES,
    BACKEND_MLX,
    Backend,
    SelectedBackend,
)
from kilin.trace_logging import NullTraceLogger, TraceSink
from kilin.workspace_resources import PROJECT_SOURCES_DIRECTORY

if TYPE_CHECKING:
    from kilin.source_manifest import SourceLifecycleResult


__all__ = [
    "project_type_ids",
    "PROJECT_TYPE_IDS",
    "ProjectTypeId",
    "ProjectProfile",
    "ProjectCreationProvenance",
    "QAProject",
    "initialize_project",
    "ProjectAlreadyExistsError",
    "WorkspaceOccupiedError",
    "synchronize_project_workspace",
    "open_project",
    "prepare_project_workspace",
    "default_project_profile",
    "configure_project",
    "delete_project",
]

# Deleted projects are moved here, beside the projects themselves.
DELETED_PROJECTS_FOLDER: Final[str] = ".deleted"

# These defaults are used only when generating a missing project profile;
# existing ``profile.ini`` values always take precedence.
_PROFILE_DEFAULTS = load_defaults_section("PROJECT_PROFILE")
_PROFILE_ALLOW_DOWNLOAD: Final[bool] = require_default_bool(
    _PROFILE_DEFAULTS, "ALLOW_DOWNLOAD", "PROJECT_PROFILE"
)
_PROFILE_TARGET_TOKENS: Final[int] = require_default_int(
    _PROFILE_DEFAULTS, "TARGET_TOKENS", "PROJECT_PROFILE"
)
_PROFILE_MAX_TOKENS: Final[int] = require_default_int(
    _PROFILE_DEFAULTS, "MAX_TOKENS", "PROJECT_PROFILE"
)
_PROFILE_OVERLAP_TOKENS: Final[int] = require_default_nonnegative_int(
    _PROFILE_DEFAULTS, "OVERLAP_TOKENS", "PROJECT_PROFILE"
)
_PROFILE_RETRIEVAL_COUNT: Final[int] = require_default_int(
    _PROFILE_DEFAULTS, "RETRIEVAL_COUNT", "PROJECT_PROFILE"
)
_PROFILE_THINKING: Final[bool] = require_default_bool(
    _PROFILE_DEFAULTS, "THINKING", "PROJECT_PROFILE"
)
_PROFILE_BLOCK_UNREQUESTED_CJK: Final[bool] = require_default_bool(
    _PROFILE_DEFAULTS, "BLOCK_UNREQUESTED_CJK", "PROJECT_PROFILE"
)
_PROFILE_TEMPERATURE: Final[float] = require_default_number(
    _PROFILE_DEFAULTS, "TEMPERATURE", "PROJECT_PROFILE", allow_zero=True
)
_PROFILE_MAX_NEW_TOKENS: Final[int] = require_default_int(
    _PROFILE_DEFAULTS, "MAX_NEW_TOKENS", "PROJECT_PROFILE"
)
if _PROFILE_MAX_TOKENS < _PROFILE_TARGET_TOKENS:
    raise ValueError(
        "PROJECT_PROFILE.MAX_TOKENS must reach TARGET_TOKENS."
    )
if _PROFILE_OVERLAP_TOKENS >= _PROFILE_TARGET_TOKENS:
    raise ValueError(
        "PROJECT_PROFILE.OVERLAP_TOKENS must be below TARGET_TOKENS."
    )

# Keep INI formatting and ordering unchanged for generated profiles.
_DEFAULT_PROFILE = """[project]
type_id = {type_id}
source = {source}
extensions = {extensions}
max_file_bytes = {max_file_bytes}

[models]
backend = {backend}
allow_download = {allow_download}
chat_mlx = {chat_mlx}
chat_torch = {chat_torch}
embedding_mlx = {embedding_mlx}
embedding_torch = {embedding_torch}
query_format = {query_format}

[chunking]
target_tokens = {target_tokens}
max_tokens = {max_tokens}
overlap_tokens = {overlap_tokens}

[retrieval]
count = {retrieval_count}

[generation]
thinking = {thinking}
temperature = {temperature}
max_new_tokens = {max_new_tokens}
block_unrequested_cjk = {block_unrequested_cjk}
"""

_EDITABLE_SETTINGS = {
    "extensions": "project",
    "max_file_bytes": "project",
    "backend": "models",
    "allow_download": "models",
    "chat_mlx": "models",
    "chat_torch": "models",
    "embedding_mlx": "models",
    "embedding_torch": "models",
    "query_format": "models",
    "target_tokens": "chunking",
    "max_tokens": "chunking",
    "overlap_tokens": "chunking",
    "retrieval_count": "retrieval",
    "thinking": "generation",
    "temperature": "generation",
    "max_new_tokens": "generation",
    "block_unrequested_cjk": "generation",
}


def _default_profile_text(
    type_id: ProjectTypeId,
    source: str,
    extensions: str,
) -> str:
    """Format the built-in profile with shared core defaults.

    Parameters
    ----------
    type_id: ProjectTypeId
        Project category written to the profile.
    source: str
        Source path written to the profile.
    extensions: str
        Comma-separated source extensions written to the profile.

    Returns
    -------
    str
        Complete profile text using packaged settings and optional project-
        type defaults for thinking and temperature.

    """

    definition = load_project_types()[type_id]
    thinking = (
        _PROFILE_THINKING
        if definition.generation_thinking is None
        else definition.generation_thinking
    )
    temperature = (
        _PROFILE_TEMPERATURE
        if definition.generation_temperature is None
        else definition.generation_temperature
    )
    return _DEFAULT_PROFILE.format(
        type_id=type_id,
        source=source,
        extensions=extensions,
        max_file_bytes=definition.max_file_bytes,
        allow_download=str(_PROFILE_ALLOW_DOWNLOAD).lower(),
        target_tokens=_PROFILE_TARGET_TOKENS,
        max_tokens=_PROFILE_MAX_TOKENS,
        overlap_tokens=_PROFILE_OVERLAP_TOKENS,
        retrieval_count=_PROFILE_RETRIEVAL_COUNT,
        thinking=str(thinking).lower(),
        temperature=temperature,
        max_new_tokens=_PROFILE_MAX_NEW_TOKENS,
        block_unrequested_cjk=str(_PROFILE_BLOCK_UNREQUESTED_CJK).lower(),
        backend=BACKEND_AUTO,
        chat_mlx=DEFAULT_CHAT_MODEL_MLX,
        chat_torch=DEFAULT_CHAT_MODEL_TORCH,
        embedding_mlx=DEFAULT_EMBEDDING_MODEL_MLX,
        embedding_torch=DEFAULT_EMBEDDING_MODEL_TORCH,
        query_format=QUERY_FORMAT_QWEN3,
    )


def project_type_ids() -> tuple[ProjectTypeId, ...]:
    """Return available project identifiers without an import-time snapshot.

    Returns
    -------
    tuple[ProjectTypeId, ...]
        Available project-type identifiers in catalog order.

    """

    return tuple(load_project_types())


def __getattr__(name: str) -> object:
    """Resolve the legacy project identifier export on demand.

    Parameters
    ----------
    name: str
        Requested module attribute.

    Returns
    -------
    object
        The requested deferred export.

    Raises
    ------
    AttributeError
        If the module does not provide the requested attribute.

    """

    if name == "PROJECT_TYPE_IDS":
        return project_type_ids()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def _require_project_type(type_id: ProjectTypeId, field: str) -> None:
    """Reject unknown or unavailable types before touching a workspace.

    Parameters
    ----------
    type_id: ProjectTypeId
        Type requested for creation or read from a saved profile.
    field: str
        Setting name used for validation diagnostics.

    """

    available = project_type_ids()
    if type_id in available:
        return
    try:
        project_type(type_id)
    except ValueError as error:
        raise ValueError(
            f"{field} must be one of: {', '.join(available) or '<none>'}. "
            f"{error}"
        ) from error
    raise ValueError(f"{field} is not available: {type_id!r}.")


def default_project_profile(type_id: ProjectTypeId) -> ProjectProfile:
    """Return the default profile for one registered project type.

    Parameters
    ----------
    type_id: ProjectTypeId
        Registered project-type identifier from ``PROJECT_TYPE_IDS``.

    Returns
    -------
    ProjectProfile
        The settings a new project of the selected type would receive.

    Raises
    ------
    ValueError
        If ``type_id`` is not one of ``PROJECT_TYPE_IDS``.

    Notes
    -----
    This parses the built-in profile template without touching a project
    directory or loading models.

    """

    _require_project_type(type_id, "type_id")
    extensions = ", ".join(load_project_types()[type_id].extensions)
    parser = ConfigParser()
    parser.read_string(
        _default_profile_text(type_id, PROJECT_SOURCES_DIRECTORY, extensions)
    )
    return _read_profile(parser)


def configure_project(
    directory: str | Path,
    settings: dict[str, object],
    *,
    trace: TraceSink | None = None,
) -> QAProject:
    """Validate and save settings without changing source ownership.

    Parameters
    ----------
    directory: str | pathlib.Path
        Local project directory, with relative paths interpreted from the
        current working directory.
    settings: dict[str, object]
        Dictionary of supported profile options to update. Unknown names are
        rejected; values are converted into INI text and then revalidated.
    trace: TraceSink | None, optional
        Optional caller-owned trace sink for configuration-change events. None
        disables those events through a null sink. Defaults to ``None``.

    Returns
    -------
    QAProject
        Reopened QAProject containing the validated updated profile.

    Raises
    ------
    ValueError
        If a setting key or resulting profile value is invalid.
    OSError
        If the profile or managed directories cannot be read or written.

    Notes
    -----
    The profile is validated before replacing profile.ini. A trace error after
    writing does not roll back the file. This updates configuration only; it
    does not reconfigure a loaded RAGSession or rebuild indexes in place.

    """

    active_trace = trace if trace is not None else NullTraceLogger()
    project = open_project(directory)
    before = asdict(project.profile)
    active_trace.emit(
        "project.configuration.requested",
        component="project",
        data={
            "project_directory": str(project.root),
            "requested_settings": settings,
            "before": before,
        },
    )
    parser = ConfigParser()
    parser.read(project.root / "profile.ini", encoding="utf-8")
    for key, value in settings.items():
        section = _EDITABLE_SETTINGS.get(key)
        if section is None:
            raise ValueError(f"Unknown project setting: {key}")
        option = "count" if key == "retrieval_count" else key
        if key == "extensions" and isinstance(value, (list, tuple)):
            value = ", ".join(value)
        parser.set(section, option, str(value))
    _read_profile(parser)
    path = project.root / "profile.ini"
    stream = StringIO()
    parser.write(stream)
    atomic_write_text(path, stream.getvalue())
    configured = open_project(project.root)
    effective = asdict(configured.profile)
    active_trace.emit(
        "project.configuration.saved",
        component="project",
        data={
            "profile_path": str(path),
            "before": before,
            "effective": effective,
        },
    )
    active_trace.settings_changed(
        "project.settings.changed",
        component="project",
        before=before,
        after=effective,
        data={"profile_path": str(path)},
    )
    return configured


@dataclass(frozen=True, slots=True)
class ProjectProfile:
    """Settings loaded from one project's profile.ini.

    Parameters
    ----------
    type_id: ProjectTypeId
        Registered project-type identifier.
    source: str
        Source folder, relative to the project or absolute.
    extensions: tuple[str, ...]
        File extensions included during scanning.
    max_file_bytes: int
        Largest source file read by KíLín.
    backend: "auto" | "mlx" | "torch"
        Preferred calculation backend.
    allow_download: bool
        Whether Hugging Face may download missing model files.
    chat_mlx: str
        Chat model IDs for the two backends.
    chat_torch: str
        Chat model IDs for the two backends.
    embedding_mlx: str
        Embedding model IDs for the two backends.
    embedding_torch: str
        Embedding model IDs for the two backends.
    query_format: "plain" | "qwen3"
        Query format expected by the embedding model.
    target_tokens: int
        Chunk size settings.
    max_tokens: int
        Chunk size settings.
    overlap_tokens: int
        Chunk size settings.
    retrieval_count: int
        Number of results requested from each retrieval stage.
    thinking: bool
        Whether compatible chat templates enable thinking.
    temperature: float
        Chat generation temperature.
    max_new_tokens: int | None
        Optional maximum generated tokens per answer.
    block_unrequested_cjk: bool
        Whether to suppress unsolicited Chinese, Japanese, and Korean
        script tokens on a best-effort basis, using original user text for
        permission. Profiles without the setting use
        ``PROJECT_PROFILE.BLOCK_UNREQUESTED_CJK``.

    Attributes
    ----------
    type_id: ProjectTypeId
        Registered project-type identifier.
    source: str
        Source folder, relative to the project or absolute.
    extensions: tuple[str, ...]
        File extensions included during scanning.
    max_file_bytes: int
        Largest source file read by KíLín.
    backend: "auto" | "mlx" | "torch"
        Preferred calculation backend.
    allow_download: bool
        Whether Hugging Face may download missing model files.
    chat_mlx: str
        Chat model IDs for the two backends.
    chat_torch: str
        Chat model IDs for the two backends.
    embedding_mlx: str
        Embedding model IDs for the two backends.
    embedding_torch: str
        Embedding model IDs for the two backends.
    query_format: "plain" | "qwen3"
        Query format expected by the embedding model.
    target_tokens: int
        Chunk size settings.
    max_tokens: int
        Chunk size settings.
    overlap_tokens: int
        Chunk size settings.
    retrieval_count: int
        Number of results requested from each retrieval stage.
    thinking: bool
        Whether compatible chat templates enable thinking.
    temperature: float
        Chat generation temperature.
    max_new_tokens: int | None
        Optional maximum generated tokens per answer.
    block_unrequested_cjk: bool
        Whether to suppress unsolicited Chinese, Japanese, and Korean
        script tokens on a best-effort basis, using original user text for
        permission. Profiles without the setting use
        ``PROJECT_PROFILE.BLOCK_UNREQUESTED_CJK``.

    Methods
    -------
    chat_model(backend)
        Return the chat model configured for one selected backend.
    embedding_model(backend)
        Return the embedding model configured for one selected backend.

    Notes
    -----
    Values normally come from the validated INI reader. Direct dataclass
    construction is not validated. Model accessors return the configured MLX
    value only for backend="mlx" and the PyTorch value otherwise. Changes
    require constructing a new profile; the dataclass fields are frozen.

    """

    type_id: ProjectTypeId
    source: str
    extensions: tuple[str, ...]
    max_file_bytes: int
    backend: Backend
    allow_download: bool
    chat_mlx: str
    chat_torch: str
    embedding_mlx: str
    embedding_torch: str
    query_format: QueryFormat
    target_tokens: int
    max_tokens: int
    overlap_tokens: int
    retrieval_count: int
    thinking: bool
    temperature: float
    max_new_tokens: int | None
    block_unrequested_cjk: bool = _PROFILE_BLOCK_UNREQUESTED_CJK

    def chat_model(self, backend: SelectedBackend) -> str:
        """Return the chat model configured for one selected backend.

        Parameters
        ----------
        backend: SelectedBackend
            Already selected "mlx" or "torch" backend; this accessor does not
            validate the value.

        Returns
        -------
        str
            The chat model configured for one selected backend.

        """

        return self.chat_mlx if backend == BACKEND_MLX else self.chat_torch

    def embedding_model(self, backend: SelectedBackend) -> str:
        """Return the embedding model configured for one selected backend.

        Parameters
        ----------
        backend: SelectedBackend
            Already selected "mlx" or "torch" backend; this accessor does not
            validate the value.

        Returns
        -------
        str
            The embedding model configured for one selected backend.

        """

        return (
            self.embedding_mlx
            if backend == BACKEND_MLX
            else self.embedding_torch
        )


@dataclass(frozen=True, slots=True)
class ProjectCreationProvenance:
    """Describe the immutable origin of a project, not its current settings.

    Attributes
    ----------
    created_with_kilin: str
        Application version of the executing runtime at creation.
    created_with_project_type: ProjectTypeId
        Identifier of the originating project type.
    created_with_project_type_version: str
        Implementation version of the captured project-type definition.
    created_with_project_type_schema_version: int
        Schema generation of the captured definition.
    created_with_project_type_sha256: str
        SHA-256 digest of the captured definition's exact JSON bytes.

    Notes
    -----
    These fields are historical evidence, not a request to pin a plugin or
    require compatibility with a particular runtime.

    """

    created_with_kilin: str
    created_with_project_type: ProjectTypeId
    created_with_project_type_version: str
    created_with_project_type_schema_version: int
    created_with_project_type_sha256: str


@dataclass(frozen=True, slots=True)
class QAProject:
    """Resolved paths and settings for one KíLín project.

    Parameters
    ----------
    root: pathlib.Path
        Project folder containing profile.ini.
    source: pathlib.Path
        Folder containing source material for the selected project type.
    indexes: pathlib.Path
        Folder containing reusable retrieval indexes.
    logs: pathlib.Path
        Folder containing persistent conversation records.
    profile: ProjectProfile
        Parsed project settings.
    creation_provenance: ProjectCreationProvenance | None, optional
        Recorded origin, or None for a project without creation metadata.
        Defaults to None.

    Attributes
    ----------
    root: pathlib.Path
        Project folder containing profile.ini.
    source: pathlib.Path
        Folder containing source material for the selected project type.
    indexes: pathlib.Path
        Folder containing reusable retrieval indexes.
    logs: pathlib.Path
        Folder containing persistent conversation records.
    profile: ProjectProfile
        Parsed project settings.
    creation_provenance: ProjectCreationProvenance | None
        Recorded origin, independent of the editable profile.

    """

    root: Path
    source: Path
    indexes: Path
    logs: Path
    profile: ProjectProfile
    creation_provenance: ProjectCreationProvenance | None = None


def initialize_project(
    directory: str | Path,
    type_id: ProjectTypeId,
    *,
    on_organization: Callable[[SourceLifecycleResult], None] | None = None,
) -> QAProject:
    """Create one project in a nonexistent or empty directory.

    Parameters
    ----------
    directory: str | pathlib.Path
        New or empty destination. Existing projects and nonempty directories
        are rejected without modification, including partial initialization.
    type_id: ProjectTypeId
        Registered project type. Every type gets the same ``sources/``
        subdirectory.

    on_organization: Callable[[SourceLifecycleResult], None] | None, optional
        Receive the semantic outcome after publication. Defaults to None.

    Returns
    -------
    QAProject
        Initialized project without loading models.

    Raises
    ------
    ProjectAlreadyExistsError
        If the destination or an ancestor already contains a profile entry.
    WorkspaceOccupiedError
        If the destination is nonempty, linked, or being initialized.
    ValueError
        If type_id or the destination is invalid.
    OSError
        If exclusive creation, resource installation, or publication fails.

    Notes
    -----
    Creation never reopens a project or adopts an existing source folder.
    Use open_project for an existing project and prepare_sources_workspace
    to copy external sources into a new managed workspace. A failed attempt
    rolls back only its own resources; profile.ini is published last without
    replacing an existing entry.

    """

    _require_project_type(type_id, "type_id")
    root = destination_path(directory)
    return _initialize_profile(root, type_id, on_organization=on_organization)


class _InitializationJournal:
    """Track only paths absent before a new project's initialization.

    Parameters
    ----------
    root: pathlib.Path
        Destination workspace. Existing user-owned files are not recorded.

    Notes
    -----
    Rollback removes newly written files and then attempts to remove empty
    directories. It does not delete existing files or recursively remove
    arbitrary user content, and cannot defend against concurrent writers.

    """

    def __init__(self, root: Path) -> None:
        """Initialize an empty collection of paths created by this attempt.

        Parameters
        ----------
        root: pathlib.Path
            Root that bounds tracked paths.

        """

        self.root = root
        self.created: set[Path] = set()

    def note(self, path: Path) -> None:
        """Record a prospective path and any absent workspace parents.

        Parameters
        ----------
        path: pathlib.Path
            File or directory that an initialization step may create.

        """

        current = path
        while current == self.root or current.is_relative_to(self.root):
            if current.exists() or current.is_symlink():
                break
            self.created.add(current)
            if current == self.root:
                break
            current = current.parent

    def rollback(self) -> None:
        """Remove created files and empty folders, preserving other data.

        Notes
        -----
        Failed cleanup is best-effort. User-owned or concurrently created
        entries in previously empty directories prevent their removal.

        """

        for path in sorted(
            self.created, key=lambda item: len(item.parts), reverse=True
        ):
            try:
                if path.is_symlink() or path.is_file():
                    path.unlink()
                elif path.is_dir():
                    path.rmdir()
            except OSError:
                continue


def _creation_provenance(
    type_id: ProjectTypeId,
) -> ProjectCreationProvenance:
    """Capture the executing application and selected catalog identity.

    Parameters
    ----------
    type_id: ProjectTypeId
        Available project type selected for creation.

    Returns
    -------
    ProjectCreationProvenance
        Complete origin of the new project.

    Raises
    ------
    ValueError
        If the application version is malformed or the catalog does not
        provide a complete available identity.

    """

    import kilin

    info = project_type_catalog().get(type_id)
    if (info is None or not info.available or info.version is None
            or info.schema_version is None or info.sha256 is None):
        raise ValueError(f"Missing creation identity for {type_id!r}.")
    app = _require_creation_application_version(kilin.__version__)
    return ProjectCreationProvenance(
        app, type_id, info.version, info.schema_version, info.sha256,
    )


def _prepared_profile(
    type_id: ProjectTypeId,
    source: str,
    settings: dict[str, object] | None,
) -> tuple[str, ProjectProfile, ProjectCreationProvenance]:
    """Validate and render the complete profile before filesystem writes.

    Parameters
    ----------
    type_id: ProjectTypeId
        Validated project-type identifier.
    source: str
        Initial source folder recorded in the profile.
    settings: dict[str, object] | None
        Optional overrides accepted by ``configure_project``.

    Returns
    -------
    tuple[str, ProjectProfile, ProjectCreationProvenance]
        Final profile text, parsed settings, and captured creation identity.

    """

    extensions = ", ".join(load_project_types()[type_id].extensions)
    text = _default_profile_text(type_id, source, extensions)
    parser = ConfigParser()
    parser.read_string(text)
    if settings:
        for key, value in settings.items():
            section = _EDITABLE_SETTINGS.get(key)
            if section is None:
                raise ValueError(f"Unknown project setting: {key}")
            option = "count" if key == "retrieval_count" else key
            if key == "extensions" and isinstance(value, (list, tuple)):
                value = ", ".join(value)
            parser.set(section, option, str(value))
    profile = _read_profile(parser)
    provenance = _creation_provenance(type_id)
    parser["metadata"] = {
        key: str(value) for key, value in asdict(provenance).items()
    }
    stream = StringIO()
    parser.write(stream)
    return stream.getvalue(), profile, provenance


@contextmanager
def _preparing_project(
    root: Path,
    type_id: ProjectTypeId,
    *,
    settings: dict[str, object] | None = None,
    allocate: bool = False,
    on_organization: Callable[[SourceLifecycleResult], None] | None = None,
) -> Iterator[tuple[QAProject, _InitializationJournal]]:
    """Reserve a new project, initialize resources, and publish its profile.

    Every creation path uses this context, so every new project keeps its
    sources in ``sources/`` whatever its project type.

    Parameters
    ----------
    root: pathlib.Path
        Explicit destination or preferred default directory.
    type_id: ProjectTypeId
        Registered project type.
    settings: dict[str, object] | None, optional
        Profile overrides validated before creation. Defaults to None.
    allocate: bool, optional
        Reserve a fresh numbered sibling if root already exists. Defaults
        to False, requiring root itself to be nonexistent or empty.

    on_organization: Callable[[SourceLifecycleResult], None] | None, optional
        Receive the semantic outcome after publication. Defaults to None.

    Yields
    ------
    tuple[QAProject, _InitializationJournal]
        Provisional project and rollback journal owned by this attempt.

    Notes
    -----
    This context never opens or configures an existing project. Every caller
    holds the same exclusive creation marker until profile.ini is published
    without replacement. A failed attempt removes only journaled resources.

    """

    if on_organization is not None and not callable(on_organization):
        raise TypeError("on_organization must be callable or None.")
    text, profile, provenance = _prepared_profile(
        type_id, PROJECT_SOURCES_DIRECTORY, settings
    )
    layout = plan_project_layout(type_id)
    with claim_workspace(root, allocate=allocate) as actual_root:
        root = actual_root
        profile_path = root / "profile.ini"
        journal = _InitializationJournal(root)
        for name in CORE_PROJECT_FOLDERS:
            journal.note(root / name)
        for resource in layout.resources:
            journal.note(root / resource.destination)
        source_path = root / PROJECT_SOURCES_DIRECTORY
        journal.note(source_path)
        try:
            source_path.mkdir(parents=True, exist_ok=True)
            ensure_project_folders(root)
            install_project_resources(root, layout)
            provisional = QAProject(
                root=root,
                source=source_path.resolve(strict=True),
                indexes=root / "indexes",
                logs=root / "logs",
                profile=profile,
                creation_provenance=provenance,
            )
            yield provisional, journal
            # Accept the final copied source inventory inside this creation
            # transaction, before publishing the profile to other readers.
            from kilin.source_manifest import (
                SOURCE_MANIFEST_FILE, _initialize_during_creation,
            )

            journal.note(root / SOURCE_MANIFEST_FILE)
            organization = _initialize_during_creation(provisional)
            try:
                atomic_create_text(profile_path, text)
            except FileExistsError as error:
                raise ProjectAlreadyExistsError(root) from error
        except BaseException:
            journal.rollback()
            raise
    # Call adapters only after profile publication and creation ownership.
    if on_organization is not None:
        from kilin.source_manifest import _report_lifecycle

        _report_lifecycle(organization, on_organization)


def _initialize_profile(
    root: Path, type_id: ProjectTypeId, *,
    on_organization: Callable[[SourceLifecycleResult], None] | None = None,
) -> QAProject:
    """Create a project profile after successful resource initialization.

    Parameters
    ----------
    root: pathlib.Path
        Workspace root.
    type_id: ProjectTypeId
        Expected project type.

    on_organization: Callable[[SourceLifecycleResult], None] | None, optional
        Receive the semantic outcome after publication. Defaults to None.

    Returns
    -------
    QAProject
        Opened and validated project.

    """

    with _preparing_project(root, type_id, on_organization=on_organization):
        pass
    return open_project(root)


def prepare_project_workspace(
    source_directory: str | Path,
    type_id: ProjectTypeId,
    workspace_root: str | Path,
    *,
    on_organization: Callable[[SourceLifecycleResult], None] | None = None,
) -> QAProject:
    """Create a fresh single-source mirror without reusing any workspace.

    Parameters
    ----------
    source_directory: str | pathlib.Path
        Existing source directory. Originals are never modified.
    type_id: ProjectTypeId
        Registered project type for the new mirror.
    workspace_root: str | pathlib.Path
        Parent for project_<source-name>, then -2, -3, and subsequent free
        names. Existing directories are skipped even for the same source.

    on_organization: Callable[[SourceLifecycleResult], None] | None, optional
        Receive the semantic outcome after publication. Defaults to None.

    Returns
    -------
    QAProject
        Independent project containing selected source copies, in its
        ``sources/`` folder, and provenance.

    Raises
    ------
    ValueError
        If the project type or source/destination relationship is invalid,
        or the source is a filesystem root.
    OSError
        If scanning, exclusive creation, copying, or publication fails.

    Notes
    -----
    Repeated calls create independent projects. To deliberately synchronize
    an existing mirror, use synchronize_project_workspace with its explicit
    destination. Initial creation is rolled back on failure and publishes
    profile.ini last, without replacing an existing entry.

    """

    _require_project_type(type_id, "type_id")
    source = Path(source_directory).expanduser().resolve(strict=True)
    if not source.is_dir():
        raise NotADirectoryError(f"Choose a source folder: {source}")
    if source == Path(source.anchor):
        raise ValueError(f"Choose a source folder, not the drive: {source}")
    if not str(workspace_root).strip():
        raise ValueError("Choose a workspace parent folder.")
    sandbox = Path(workspace_root).expanduser().resolve()
    if sandbox == source:
        raise ValueError("The workspace folder must differ from the source.")
    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "-", source.name).strip("-._")
    safe_name = safe_name or "project"
    preferred = sandbox / f"project_{safe_name}"
    with _preparing_project(
        preferred, type_id, allocate=True, on_organization=on_organization,
    ) as (project, journal):
        _synchronize_snapshot(project, source, sandbox, journal)
    return open_project(project.root)


def synchronize_project_workspace(
    source_directory: str | Path, project_directory: str | Path,
    *,
    on_organization: Callable[[SourceLifecycleResult], None] | None = None,
) -> QAProject:
    """Deliberately synchronize a single-source mirror, not a new project.

    Parameters
    ----------
    source_directory: str | pathlib.Path
        Original repository to scan. Its identity must match any valid saved
        provenance. An unreadable manifest may be rebuilt from this explicit
        source after profile and layout validation.
    project_directory: str | pathlib.Path
        Existing mirror workspace. Missing or invalid profiles are errors;
        this operation never creates or changes the project profile.

    on_organization: Callable[[SourceLifecycleResult], None] | None, optional
        Receive the semantic outcome after publication. Defaults to None.

    Returns
    -------
    QAProject
        Existing project after the managed snapshot is synchronized.

    Raises
    ------
    ValueError
        If source provenance or the managed source layout conflicts.
    OSError
        If the project cannot be opened or synchronization fails.

    Notes
    -----
    Unlike cumulative add_project_sources, this explicit operation may replace
    local snapshot edits and remove copies deleted from the original. The
    copy is the project's saved source folder: ``sources/`` for new mirrors,
    the original's name for older ones, which are never renamed. Existing
    resource templates are not restored. Synchronization is not atomic across
    all files; a failure may leave earlier snapshot changes in place.

    """

    requested = Path(project_directory).expanduser()
    if requested.is_symlink():
        raise ValueError("Managed workspace root must not be a symbolic link.")
    project = open_project(project_directory)
    source = Path(source_directory).expanduser().resolve(strict=True)
    if not source.is_dir():
        raise NotADirectoryError(f"Choose a source folder: {source}")
    if source == project.root or source.is_relative_to(project.root):
        raise ValueError("The source must be outside the mirror workspace.")
    saved = _read_json_if_possible(project.root / "source_snapshot.json")
    if saved is not None and saved.get("source_directory") not in (
        None, str(source)
    ):
        raise ValueError("The source conflicts with saved mirror provenance.")
    from kilin.source_manifest import _reconcile_source_operation

    with _reconcile_source_operation(project, callback=on_organization):
        _synchronize_snapshot(project, source, project.root.parent, None)
    return open_project(project.root)


def _synchronize_snapshot(
    project: QAProject,
    source: Path,
    sandbox: Path,
    journal: _InitializationJournal | None,
) -> None:
    """Apply the existing selected-file mirroring algorithm explicitly.

    Parameters
    ----------
    project: QAProject
        New provisional or explicitly opened mirror project.
    source: pathlib.Path
        Original source directory.
    sandbox: pathlib.Path
        Workspace parent excluded when it lies inside the original source.
    journal: _InitializationJournal | None
        New-project rollback journal, or None for an intentional update.

    """

    root = project.root
    # New mirrors copy into sources/; mirrors created before that convention
    # keep the original's name and are never renamed. No other folder is
    # accepted, because a rebuild replaces the whole copy.
    snapshot = next(
        (
            path
            for path in (root / PROJECT_SOURCES_DIRECTORY, root / source.name)
            if path.resolve() == project.source
        ),
        None,
    )
    if snapshot is None:
        raise ValueError(
            "Managed workspace project.source must be "
            f"{PROJECT_SOURCES_DIRECTORY}/ or, for an older mirror, "
            f"{source.name}/."
        )
    if snapshot.is_symlink():
        raise ValueError("Managed source copy must not be a symbolic link.")
    excludes: tuple[str, ...] = ()
    if sandbox.is_relative_to(source):
        excludes = (sandbox.relative_to(source).as_posix(),)

    report = scan_repository(
        source,
        extensions=project.profile.extensions,
        exclude_paths=excludes,
        max_file_bytes=project.profile.max_file_bytes,
    )
    current_manifest = build_repository_manifest(report)
    snapshot_manifest_path = root / "source_snapshot.json"
    saved_manifest = _read_json_if_possible(snapshot_manifest_path)
    try:
        changes = compare_repository_manifests(
            saved_manifest,
            current_manifest,
        )
    except ValueError:
        saved_manifest = None
        changes = compare_repository_manifests(None, current_manifest)

    # The saved source manifest alone cannot detect edits to the managed
    # copy. Verify selected copied bytes before using the incremental diff.
    # A divergent snapshot is rebuilt, not synchronized on top of untrusted
    # content (including unexpected selected files and symbolic links).
    if saved_manifest is not None and not _snapshot_matches_manifest(
        snapshot, project.profile, saved_manifest
    ):
        saved_manifest = None
        changes = compare_repository_manifests(None, current_manifest)

    if not bool(changes["matches"]):
        if saved_manifest is None:
            shutil.rmtree(snapshot)
            snapshot.mkdir(parents=True, exist_ok=True)

        for relative in changes["removed"]:
            target = snapshot / str(relative)
            if target.is_file() or target.is_symlink():
                target.unlink()

        for relative in [*changes["added"], *changes["modified"]]:
            source_path = source / str(relative)
            target = snapshot / str(relative)
            if journal is not None:
                journal.note(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            # A failed copy must not leave a partial selected file behind.
            with NamedTemporaryFile(
                dir=target.parent, prefix=f".{target.name}.",
                suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
            try:
                shutil.copy2(source_path, temporary)
                temporary.replace(target)
            finally:
                temporary.unlink(missing_ok=True)

        _remove_empty_directories(snapshot)

    # Always record ownership, including the zero-file case.  This lets the
    # next open distinguish different sources with the same basename.
    manifest_payload = {
        **current_manifest,
        "source_directory": str(source),
    }
    if journal is not None:
        journal.note(snapshot_manifest_path)
    _write_json(snapshot_manifest_path, manifest_payload)


def _snapshot_matches_manifest(
    snapshot: Path,
    profile: ProjectProfile,
    manifest: dict[str, object],
) -> bool:
    """Verify that selected copied files still match their saved hashes.

    Parameters
    ----------
    snapshot: pathlib.Path
        Managed copy of the original source directory.
    profile: ProjectProfile
        Profile defining the literal extensions and file-size limit.
    manifest: dict[str, object]
        Previously validated source manifest used to construct the copy.

    Returns
    -------
    bool
        True when the selected copied content exactly matches the manifest.

    Raises
    ------
    ValueError
        If the snapshot cannot be scanned completely.
    OSError
        If files cannot be read or change while their hashes are computed.

    Notes
    -----
    Selected files are rehashed on each workspace preparation, including
    when the source manifest is unchanged. Unselected files are not part of
    this integrity contract. A mismatched copy is rebuilt by the caller.

    """

    report = scan_repository(
        snapshot,
        extensions=profile.extensions,
        max_file_bytes=profile.max_file_bytes,
    )
    copied_manifest = build_repository_manifest(report)
    return bool(compare_repository_manifests(manifest, copied_manifest)[
        "matches"
    ])


def open_project(directory: str | Path) -> QAProject:
    """Validate and open a configured project without modifying its files.

    Parameters
    ----------
    directory: str | pathlib.Path
        Folder containing profile.ini.

    Returns
    -------
    QAProject
        Resolved project paths and checked settings.

    Raises
    ------
    FileNotFoundError
        If the project, profile, or configured source folder is missing.
    NotADirectoryError
        If the project or source path is not a folder.
    ValueError
        If a profile setting is missing or invalid.

    Notes
    -----
    The root and configured source must already be directories and profile.ini
    must exist. A profile may name an absolute source outside the project. The
    function validates any existing managed folders, rejecting links and
    nondirectories, but never creates missing folders or restores templates.
    It loads no models. A pending creation marker is an error, not permission
    to finish or repair a partial project.

    """

    return _read_project(directory, require_registered_type=True)


def _read_project(
    directory: str | Path, *, require_registered_type: bool,
) -> QAProject:
    """Inspect a project with an explicit execution-eligibility policy.

    Parameters
    ----------
    directory: str | pathlib.Path
        Existing workspace containing a saved profile.
    require_registered_type: bool
        Require the current runtime's available project type. False is
        reserved for historical recording inspection; it still validates
        the identifier syntax, settings and filesystem layout, but must
        not initialize the current plugin catalogs.

    Returns
    -------
    QAProject
        Resolved paths and validated saved profile, not an active session.

    """

    root = Path(directory).expanduser().resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError(f"Choose a project folder: {root}")

    marker = root / ".kilin-creating"
    if marker.exists() or marker.is_symlink():
        raise WorkspaceOccupiedError(root, "Project creation is incomplete")

    profile_path = root / "profile.ini"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Missing project profile: {profile_path}")

    parser = ConfigParser()
    parser.read(profile_path, encoding="utf-8")
    profile = _read_profile(
        parser, require_registered_type=require_registered_type,
    )
    provenance = _read_creation_provenance(parser)
    source = Path(profile.source).expanduser()
    if not source.is_absolute():
        source = root / source
    source = source.resolve(strict=True)
    if not source.is_dir():
        raise NotADirectoryError(f"Choose a source folder: {source}")

    for name in CORE_PROJECT_FOLDERS:
        folder = root / name
        if folder.is_symlink():
            raise ValueError(f"Project folder must not be a link: {folder}")
        if folder.exists() and not folder.is_dir():
            raise ValueError(f"Project folder must be a directory: {folder}")
    indexes = root / "indexes"
    logs = root / "logs"
    return QAProject(
        root=root,
        source=source,
        indexes=indexes,
        logs=logs,
        profile=profile,
        creation_provenance=provenance,
    )


def delete_project(directory: str | Path) -> Path:
    """Move a project into the ``.deleted`` folder beside it.

    Deletion keeps the files, like deleting a conversation: the project
    leaves the projects list but can be moved back by hand. A project of the
    same name already there is kept, and the moved one gets a ``_2``,
    ``_3``, ... suffix.

    Parameters
    ----------
    directory: str | pathlib.Path
        Folder containing profile.ini.

    Returns
    -------
    pathlib.Path
        Where the project now is.

    Raises
    ------
    FileNotFoundError
        If the folder or its profile.ini is missing.
    ValueError
        If the folder or the ``.deleted`` folder is a link, or ``.deleted`` is
        itself a project.
    OSError
        If the folder cannot be created or the project cannot be moved.

    Notes
    -----
    The caller closes the project first; nothing here checks whether it is
    open.

    """

    given = Path(directory).expanduser()
    if given.is_symlink():
        raise ValueError(f"Project folder must not be a link: {given}")
    root = given.resolve(strict=True)
    if not (root / "profile.ini").is_file():
        raise FileNotFoundError(f"Missing project profile: {root}")
    deleted = root.parent / DELETED_PROJECTS_FOLDER
    if deleted.is_symlink():
        raise ValueError(f"The deleted folder must not be a link: {deleted}")
    if (deleted / "profile.ini").exists():
        raise ValueError(f"{deleted} is a project, so nothing is moved there.")
    deleted.mkdir(exist_ok=True)
    destination = deleted / root.name
    number = 2
    while destination.exists() or destination.is_symlink():
        destination = deleted / f"{root.name}_{number}"
        number += 1
    root.rename(destination)
    return destination


def _read_json_if_possible(path: Path) -> dict[str, object] | None:
    """Return one JSON object, or ``None`` when it is missing or invalid.

    Parameters
    ----------
    path: pathlib.Path
        Local JSON path to read or replace.

    Returns
    -------
    dict[str, object] | None
        Decoded dictionary when an existing file can be read as a JSON object,
        otherwise None.

    Notes
    -----
    This helper deliberately treats missing, unreadable, and malformed JSON as
    an unavailable baseline.

    """

    if not path.is_file():
        return None
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return value if isinstance(value, dict) else None


def _write_json(path: Path, value: dict[str, object]) -> None:
    """Atomically write one readable JSON object.

    Parameters
    ----------
    path: pathlib.Path
        Local JSON path to read or replace.
    value: dict[str, object]
        Dictionary serialized into the JSON file.

    Notes
    -----
    The implementation writes through a temporary file and replaces the target.
    It does not lock against other writers or commit related files as a group.

    """

    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(
        path, json.dumps(value, indent=2, sort_keys=True) + "\n"
    )


def _remove_empty_directories(root: Path) -> None:
    """Remove empty snapshot directories left after deleted source files.

    Parameters
    ----------
    root: pathlib.Path
        Directory whose empty descendant directories should be removed.

    Notes
    -----
    Directories are attempted deepest first. Nonempty or otherwise unremovable
    directories are left in place; OSError is suppressed.

    """

    directories = sorted(
        (path for path in root.rglob("*") if path.is_dir()),
        key=lambda path: len(path.parts),
        reverse=True,
    )
    for directory in directories:
        try:
            directory.rmdir()
        except OSError:
            pass


def _read_profile(
    parser: ConfigParser, *, require_registered_type: bool = True,
) -> ProjectProfile:
    """Read and validate every supported project setting.

    Parameters
    ----------
    parser: ConfigParser
        ConfigParser containing the profile sections and values.
    require_registered_type: bool, optional
        Validate against the live catalog (default). False checks only the
        identifier grammar, for offline historical inspection.

    Returns
    -------
    ProjectProfile
        ProjectProfile with parsed source, backend, model, chunking, retrieval,
        and generation fields.

    Raises
    ------
    ValueError
        If required profile values are missing, unsupported, malformed, or
        violate the implemented numeric bounds.

    Notes
    -----
    Temperatures must be finite and nonnegative. Literal extension grammar
    is shared with the repository scanner to reject invalid settings early.

    """

    type_id_value = _required(parser, "project", "type_id")
    if require_registered_type:
        _require_project_type(type_id_value, "project.type_id")
    elif not _ID_PATTERN.fullmatch(type_id_value):
        raise ValueError("Invalid project.type_id in saved profile.")
    type_id = cast("ProjectTypeId", type_id_value)

    extensions = tuple(
        part.strip()
        for part in _required(
            parser,
            "project",
            "extensions",
        ).split(",")
        if part.strip()
    )
    if not extensions or any(
        not extension.startswith(".") for extension in extensions
    ):
        raise ValueError("project.extensions must contain values like .py.")
    try:
        extensions = normalize_extensions(extensions)
    except ValueError as error:
        raise ValueError(
            f"project.extensions must contain literal suffixes: {error}"
        ) from error

    backend_value = _required(parser, "models", "backend")
    if backend_value not in BACKEND_CHOICES:
        raise ValueError("models.backend must be auto, mlx, or torch.")
    backend = cast("Backend", backend_value)

    query_value = _required(parser, "models", "query_format")
    if query_value not in QUERY_FORMAT_CHOICES:
        raise ValueError("models.query_format must be plain or qwen3.")
    query_format = cast("QueryFormat", query_value)

    target_tokens = _positive_integer(
        parser,
        "chunking",
        "target_tokens",
    )
    max_tokens = _positive_integer(parser, "chunking", "max_tokens")
    overlap_tokens = _non_negative_integer(
        parser,
        "chunking",
        "overlap_tokens",
    )
    if max_tokens < target_tokens:
        raise ValueError("chunking.max_tokens must reach target_tokens.")
    if overlap_tokens >= target_tokens:
        raise ValueError(
            "chunking.overlap_tokens must be below target_tokens."
        )

    temperature = _float(parser, "generation", "temperature")
    if not isfinite(temperature):
        raise ValueError("generation.temperature must be finite.")
    if temperature < 0:
        raise ValueError("generation.temperature cannot be negative.")

    return ProjectProfile(
        type_id=type_id,
        source=_required(parser, "project", "source"),
        extensions=extensions,
        max_file_bytes=_positive_integer(
            parser,
            "project",
            "max_file_bytes",
        ),
        backend=backend,
        allow_download=_boolean(
            parser,
            "models",
            "allow_download",
        ),
        chat_mlx=_required(parser, "models", "chat_mlx"),
        chat_torch=_required(parser, "models", "chat_torch"),
        embedding_mlx=_required(parser, "models", "embedding_mlx"),
        embedding_torch=_required(parser, "models", "embedding_torch"),
        query_format=query_format,
        target_tokens=target_tokens,
        max_tokens=max_tokens,
        overlap_tokens=overlap_tokens,
        retrieval_count=_positive_integer(
            parser,
            "retrieval",
            "count",
        ),
        thinking=_boolean(parser, "generation", "thinking"),
        temperature=temperature,
        max_new_tokens=_optional_integer(
            parser,
            "generation",
            "max_new_tokens",
        ),
        # Optional, so profiles written before this setting stay valid.
        block_unrequested_cjk=(
            _boolean(parser, "generation", "block_unrequested_cjk")
            if parser.has_option("generation", "block_unrequested_cjk")
            else _PROFILE_BLOCK_UNREQUESTED_CJK
        ),
    )


def _require_creation_application_version(value: object) -> str:
    """Validate the application release recorded in project provenance.

    Parameters
    ----------
    value: object
        Application version to capture or read from saved metadata.

    Returns
    -------
    str
        Original canonical release string, without normalization.

    Raises
    ------
    ValueError
        If the value is not a supported canonical release spelling.

    Notes
    -----
    Historical versions are not compared with the current runtime or the
    native build limits. Only the canonical stable, beta and RC syntax
    defined in the versioning policy is required.

    """

    number = r"(?:0|[1-9][0-9]*)"
    pattern = rf"{number}\.{number}\.{number}(?:(?:b|rc)[1-9][0-9]*)?"
    if not isinstance(value, str) or re.fullmatch(pattern, value) is None:
        raise ValueError(
            "Invalid metadata.created_with_kilin: "
            f"{value!r} is not a canonical KíLín release version."
        )
    return value


def _read_creation_provenance(
    parser: ConfigParser,
) -> ProjectCreationProvenance | None:
    """Read historical creation metadata without consulting the catalog.

    Parameters
    ----------
    parser: ConfigParser
        Existing project profile, already read without modifying files.

    Returns
    -------
    ProjectCreationProvenance | None
        Complete recorded identity, or None when the section is absent.

    Raises
    ------
    ValueError
        If a present creation record is incomplete or malformed.

    Notes
    -----
    Historical versions need not equal the currently supported versions.
    An absent section is not backfilled, and invalid records are never
    rewritten or replaced with the active identity.

    """

    section = "metadata"
    if not parser.has_section(section):
        return None
    app = _require_creation_application_version(
        _required(parser, section, "created_with_kilin"),
    )
    type_id = _required(parser, section, "created_with_project_type")
    if _ID_PATTERN.fullmatch(type_id) is None:
        raise ValueError("Invalid metadata.created_with_project_type.")
    version = _require_semver(
        _required(parser, section, "created_with_project_type_version"),
        "metadata.created_with_project_type_version",
    )
    schema = _required(
        parser, section, "created_with_project_type_schema_version",
    )
    if re.fullmatch(r"[1-9][0-9]*", schema) is None:
        raise ValueError(
            "Invalid metadata.created_with_project_type_schema_version."
        )
    digest = _required(parser, section, "created_with_project_type_sha256")
    if re.fullmatch(r"[0-9a-f]{64}", digest) is None:
        raise ValueError("Invalid metadata.created_with_project_type_sha256.")
    return ProjectCreationProvenance(app, type_id, version, int(schema),
                                     digest)


def _required(parser: ConfigParser, section: str, option: str) -> str:
    """Return one required, non-empty profile value.

    Parameters
    ----------
    parser: ConfigParser
        ConfigParser containing the profile sections and values.
    section: str
        INI section containing the requested option.
    option: str
        Name of the option within that INI section.

    Returns
    -------
    str
        One required, non-empty profile value.

    Raises
    ------
    ValueError
        If the section/option is missing or its stripped text is empty.

    """

    if not parser.has_option(section, option):
        raise ValueError(f"Missing profile setting: {section}.{option}.")
    value = parser.get(section, option).strip()
    if not value:
        raise ValueError(f"Profile setting {section}.{option} is empty.")
    return value


def _positive_integer(
    parser: ConfigParser,
    section: str,
    option: str,
) -> int:
    """Return one positive whole-number profile value.

    Parameters
    ----------
    parser: ConfigParser
        ConfigParser containing the profile sections and values.
    section: str
        INI section containing the requested option.
    option: str
        Name of the option within that INI section.

    Returns
    -------
    int
        One positive whole-number profile value.

    Raises
    ------
    ValueError
        If the option is not an integer or is not positive.

    """

    value = _integer(parser, section, option)
    if value < 1:
        raise ValueError(f"{section}.{option} must be positive.")
    return value


def _non_negative_integer(
    parser: ConfigParser,
    section: str,
    option: str,
) -> int:
    """Return one non-negative whole-number profile value.

    Parameters
    ----------
    parser: ConfigParser
        ConfigParser containing the profile sections and values.
    section: str
        INI section containing the requested option.
    option: str
        Name of the option within that INI section.

    Returns
    -------
    int
        One non-negative whole-number profile value.

    Raises
    ------
    ValueError
        If the option is not an integer or is negative.

    """

    value = _integer(parser, section, option)
    if value < 0:
        raise ValueError(f"{section}.{option} cannot be negative.")
    return value


def _integer(parser: ConfigParser, section: str, option: str) -> int:
    """Return one whole-number profile value.

    Parameters
    ----------
    parser: ConfigParser
        ConfigParser containing the profile sections and values.
    section: str
        INI section containing the requested option.
    option: str
        Name of the option within that INI section.

    Returns
    -------
    int
        One whole-number profile value.

    Raises
    ------
    ValueError
        If the option is missing, empty, or not a valid integer.

    """

    value = _required(parser, section, option)
    try:
        return int(value)
    except ValueError as error:
        raise ValueError(
            f"{section}.{option} must be a whole number."
        ) from error


def _optional_integer(
    parser: ConfigParser,
    section: str,
    option: str,
) -> int | None:
    """Return a positive integer or None from one profile value.

    Parameters
    ----------
    parser: ConfigParser
        ConfigParser containing the profile sections and values.
    section: str
        INI section containing the requested option.
    option: str
        Name of the option within that INI section.

    Returns
    -------
    int | None
        A positive integer or None from one profile value.

    Raises
    ------
    ValueError
        If the option is neither the supported none spelling nor a positive
        integer.

    """

    value = _required(parser, section, option)
    if value.casefold() == "none":
        return None
    try:
        parsed = int(value)
    except ValueError as error:
        raise ValueError(
            f"{section}.{option} must be positive or none."
        ) from error
    if parsed < 1:
        raise ValueError(f"{section}.{option} must be positive or none.")
    return parsed


def _boolean(parser: ConfigParser, section: str, option: str) -> bool:
    """Return one Boolean profile value.

    Parameters
    ----------
    parser: ConfigParser
        ConfigParser containing the profile sections and values.
    section: str
        INI section containing the requested option.
    option: str
        Name of the option within that INI section.

    Returns
    -------
    bool
        One Boolean profile value.

    Raises
    ------
    ValueError
        If the option is missing or is not a supported ConfigParser Boolean
        spelling.

    """

    _required(parser, section, option)
    try:
        return parser.getboolean(section, option)
    except ValueError as error:
        raise ValueError(
            f"{section}.{option} must be true or false."
        ) from error


def _float(parser: ConfigParser, section: str, option: str) -> float:
    """Return one numeric profile value.

    Parameters
    ----------
    parser: ConfigParser
        ConfigParser containing the profile sections and values.
    section: str
        INI section containing the requested option.
    option: str
        Name of the option within that INI section.

    Returns
    -------
    float
        One numeric profile value.

    Raises
    ------
    ValueError
        If the required option cannot be converted to float.

    Notes
    -----
    Conversion alone permits non-finite values; ``_read_profile`` rejects
    them after parsing.

    """

    value = _required(parser, section, option)
    try:
        return float(value)
    except ValueError as error:
        raise ValueError(f"{section}.{option} must be a number.") from error
