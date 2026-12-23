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
    settings. Require every current core field and the immutable creation
    provenance captured independently of the editable profile. Missing
    persisted fields are errors, not requests for creation defaults.

- **GUI-independent workspace layout**

    Create shared folders and install selected tool resources in the core.

- **Managed source copy**

    Track and verify selected source and snapshot content using SHA-256.

- **Explicit configuration**

    Update supported profile options while preserving other INI fields.

Module Structure
----------------

- ``project_type_ids``

    Available project-type IDs in catalog order, not an enum.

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
...     kilin.project_type_ids()[0]
... )

"""

from __future__ import annotations

from configparser import ConfigParser
from contextlib import contextmanager
from dataclasses import asdict, dataclass, replace
from io import StringIO
import json
from math import isfinite
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile
from typing import Callable, Final, Iterator, Literal, TYPE_CHECKING, cast

from kilin.atomic_writes import atomic_create_text, atomic_write_text
from kilin._source_ownership import (
    read_mirror_manifest, source_ownership, validate_mirror_manifest,
)
from kilin._project_creation import (
    ProjectAlreadyExistsError,
    WorkspaceOccupiedError,
    claim_workspace,
    destination_path,
)
from kilin._seeds import new_seed, parse_seed
from kilin.defaults import (
    load_defaults_section,
    require_default_bool,
    require_default_int,
    require_default_nonnegative_int,
    require_default_number,
    require_default_string,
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
    validate_project_sources,
)
from kilin.query_formats import (
    QUERY_FORMAT_CHOICES,
    QUERY_FORMAT_QWEN3,
    QueryFormat,
)
from kilin.repository import (
    build_repository_manifest,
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
from kilin.trace_logging import NullTraceLogger, TraceLogger, TraceSink
from kilin.sources._extraction import OCR_MODES, OcrMode
from kilin.sources._text_cache import _ocr_available
from kilin.workspace_resources import PROJECT_SOURCES_DIRECTORY

if TYPE_CHECKING:
    from kilin.source_manifest import SourceLifecycleResult


__all__ = [
    "project_type_ids",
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

# These defaults are used when generating a missing project profile;
# existing ``profile.ini`` values always take precedence. Older profiles
# without PDF policy use the fixed automatic fallback.
_PROFILE_DEFAULTS = load_defaults_section("PROJECT_PROFILE")
_PROFILE_OCR_MODE = require_default_string(
    _PROFILE_DEFAULTS, "OCR_MODE", "PROJECT_PROFILE"
)
if _PROFILE_OCR_MODE not in OCR_MODES:
    raise ValueError("PROJECT_PROFILE.OCR_MODE must be off, auto, or force.")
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
_PROFILE_THINKING_TEMPERATURE: Final[float] = require_default_number(
    _PROFILE_DEFAULTS, "THINKING_TEMPERATURE", "PROJECT_PROFILE",
    allow_zero=True,
)
_PROFILE_MAX_NEW_TOKENS: Final[int | None] = (
    None if _PROFILE_DEFAULTS["MAX_NEW_TOKENS"] is None else
    require_default_int(_PROFILE_DEFAULTS, "MAX_NEW_TOKENS", "PROJECT_PROFILE")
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

[pdf]
ocr_mode = {ocr_mode}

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
thinking_temperature = {thinking_temperature}
max_new_tokens = {max_new_tokens}
block_unrequested_cjk = {block_unrequested_cjk}
seed = none
"""

_EDITABLE_SETTINGS = {
    "extensions": "project",
    "max_file_bytes": "project",
    "ocr_mode": "pdf",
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
    "thinking_temperature": "generation",
    "max_new_tokens": "generation",
    "block_unrequested_cjk": "generation",
    "seed": "generation",
}


def _default_profile_text(
    type_id: ProjectTypeId,
    extensions: str,
) -> str:
    """Format the built-in profile with shared core defaults.

    Parameters
    ----------
    type_id: ProjectTypeId
        Project category written to the profile.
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
        source=PROJECT_SOURCES_DIRECTORY,
        extensions=extensions,
        max_file_bytes=definition.max_file_bytes,
        ocr_mode=_PROFILE_OCR_MODE,
        allow_download=str(_PROFILE_ALLOW_DOWNLOAD).lower(),
        target_tokens=_PROFILE_TARGET_TOKENS,
        max_tokens=_PROFILE_MAX_TOKENS,
        overlap_tokens=_PROFILE_OVERLAP_TOKENS,
        retrieval_count=_PROFILE_RETRIEVAL_COUNT,
        thinking=str(thinking).lower(),
        temperature=temperature,
        thinking_temperature=(
            _PROFILE_THINKING_TEMPERATURE
            if definition.generation_thinking_temperature is None
            else definition.generation_thinking_temperature
        ),
        max_new_tokens=(
            definition.generation_max_new_tokens
            if (definition.generation_max_new_tokens_explicit
                or definition.generation_max_new_tokens is not None)
            else _PROFILE_MAX_NEW_TOKENS
        ),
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
        Registered project-type identifier from ``project_type_ids()``.

    Returns
    -------
    ProjectProfile
        The settings a new project of the selected type would receive.

    Raises
    ------
    ValueError
        If ``type_id`` is not one of ``project_type_ids()``.

    Notes
    -----
    This parses the built-in profile template without touching a project
    directory or loading models.

    """

    _require_project_type(type_id, "type_id")
    extensions = ", ".join(load_project_types()[type_id].extensions)
    parser = ConfigParser()
    parser.read_string(
        _default_profile_text(type_id, extensions)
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
    The profile is validated before replacing profile.ini. A project trace
    publishes pending diagnostics after the configuration observations. A
    trace error after writing does not roll back the file. This updates
    configuration only; it does not reconfigure a loaded RAGSession or
    rebuild indexes in place. An empty ``seed`` draws a new one, because a
    project always has a seed. Later turns use it; saved answers keep the
    seed they were made with.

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
        if section == "pdf" and not parser.has_section(section):
            parser.add_section(section)
        parser.set(section, option, str(value))
    updated = _read_profile(parser)
    if "seed" in settings and updated.seed is None:
        parser.set("generation", "seed", str(new_seed()))
    if "ocr_mode" in settings or "extensions" in settings:
        _validate_pdf_policy(updated)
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
    # Publish both observations together, including saves with no effective
    # change. Do not alter conversation trace publication scheduling.
    if (
        isinstance(active_trace, TraceLogger)
        and active_trace.scope == "project"
    ):
        active_trace.flush()
    return configured


@dataclass(frozen=True, slots=True)
class ProjectProfile:
    """Settings loaded from one project's profile.ini.

    Parameters
    ----------
    type_id: ProjectTypeId
        Registered project-type identifier.
    source: "sources"
        Canonical project source directory; no other value is supported.
    extensions: tuple[str, ...]
        File extensions included during scanning.
    max_file_bytes: int
        Largest source file read by KíLín.
    ocr_mode: {"off", "auto", "force"}
        PDF extraction policy. Defaults to automatic page recognition.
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
        Standard nonthinking temperature (0 to 2).
    thinking_temperature: float
        Independent standard thinking temperature (0 to 2).
    max_new_tokens: int | None
        Optional maximum generated tokens per answer.
    block_unrequested_cjk: bool
        Whether to suppress unsolicited Chinese, Japanese, and Korean
        script tokens on a best-effort basis, using original user text for
        permission. Required in every saved profile; the packaged default
        is used only when creating a new project.

    Attributes
    ----------
    type_id: ProjectTypeId
        Registered project-type identifier.
    source: "sources"
        Canonical project source directory; no other value is supported.
    extensions: tuple[str, ...]
        File extensions included during scanning.
    max_file_bytes: int
        Largest source file read by KíLín.
    ocr_mode: {"off", "auto", "force"}
        PDF extraction policy. Defaults to automatic page recognition.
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
        Standard nonthinking temperature (0 to 2).
    thinking_temperature: float
        Independent standard thinking temperature (0 to 2).
    max_new_tokens: int | None
        Optional maximum generated tokens per answer.
    block_unrequested_cjk: bool
        Whether to suppress unsolicited Chinese, Japanese, and Korean
        script tokens on a best-effort basis, using original user text for
        permission. Required in every saved profile; the packaged default
        is used only when creating a new project.
    seed: int | None
        Seed from which the seeds of the project's turns are calculated.
        Every new project gets one. None is a default profile, or a project
        from before projects had a seed.

    Methods
    -------
    chat_model(backend)
        Return the chat model configured for one selected backend.
    embedding_model(backend)
        Return the embedding model configured for one selected backend.

    Notes
    -----
    Values normally come from the validated INI reader. Direct dataclass
    construction defaults OCR to automatic and validates the source layout
    name and OCR policy.
    Other setting values are validated by the INI reader. Model accessors
    return the configured MLX value only for backend="mlx" and the PyTorch
    value otherwise. Changes require constructing a new profile; the
    dataclass fields are frozen.

    """

    type_id: ProjectTypeId
    source: Literal["sources"]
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
    block_unrequested_cjk: bool
    thinking_temperature: float
    ocr_mode: OcrMode = "auto"
    seed: int | None = None

    def __post_init__(self) -> None:
        """Validate the source name and PDF policy on direct construction.

        Raises
        ------
        ValueError
            If the source directory name is not exactly ``sources`` or the
            PDF OCR policy is invalid.

        """

        if self.source != PROJECT_SOURCES_DIRECTORY:
            raise ValueError("project.source must be exactly 'sources'.")
        if self.ocr_mode not in OCR_MODES:
            raise ValueError("pdf.ocr_mode must be off, auto, or force.")

    def temperature_for(self, thinking: bool) -> float:
        """Return the standard temperature for the requested mode.

        Parameters
        ----------
        thinking: bool
            Requested thinking mode.

        Returns
        -------
        float
            The independent temperature for that mode.

        """

        return self.thinking_temperature if thinking else self.temperature

    def answer_settings(self) -> dict[str, object]:
        """Return both standard temperatures and shared answer controls."""

        return {
            "temperature": self.temperature,
            "thinking_temperature": self.thinking_temperature,
            "thinking": self.thinking,
            "max_new_tokens": self.max_new_tokens,
        }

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
    creation_provenance: ProjectCreationProvenance
        Required recorded origin, captured when the project was created.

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
    creation_provenance: ProjectCreationProvenance
        Recorded origin, independent of the editable profile.

    """

    root: Path
    source: Path
    indexes: Path
    logs: Path
    profile: ProjectProfile
    creation_provenance: ProjectCreationProvenance

    def __post_init__(self) -> None:
        """Require a recorded creation identity for every project object.

        Raises
        ------
        TypeError
            If creation provenance is absent or is not the declared record.

        """

        if not isinstance(self.creation_provenance, ProjectCreationProvenance):
            raise TypeError(
                "creation_provenance must be a ProjectCreationProvenance."
            )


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
    settings: dict[str, object] | None,
) -> tuple[str, ProjectProfile, ProjectCreationProvenance]:
    """Validate and render the complete profile before filesystem writes.

    Parameters
    ----------
    type_id: ProjectTypeId
        Validated project-type identifier.
    settings: dict[str, object] | None
        Optional overrides accepted by ``configure_project``.

    Returns
    -------
    tuple[str, ProjectProfile, ProjectCreationProvenance]
        Final profile text, parsed settings, and captured creation identity.

    Notes
    -----
    A project that is not given a seed gets a random one, whatever way it is
    created, so that its answers can be repeated.

    """

    extensions = ", ".join(load_project_types()[type_id].extensions)
    text = _default_profile_text(type_id, extensions)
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
    if profile.seed is None:
        profile = replace(profile, seed=new_seed())
        parser.set("generation", "seed", str(profile.seed))
    _validate_pdf_policy(profile)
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
        type_id, settings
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
        plan = _plan_snapshot(project, source, sandbox, None)
        _synchronize_snapshot(project, source, plan, journal)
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
        Original repository to scan. Its identity must match valid saved
        mirror provenance. Missing or invalid provenance is never rebuilt.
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
    This explicit operation may replace tracked local edits and remove
    tracked copies deleted from the original. Untracked files are preserved;
    an original added at an untracked local path is a conflict. Only the
    canonical ``sources/`` directory is supported. Import ownership cannot
    coexist with mirror ownership. Validation and collision checks precede
    all writes. A later I/O failure preserves completed operations and their
    provenance; synchronization is not atomic across the whole file batch.

    """

    requested = Path(project_directory).expanduser()
    if requested.is_symlink() or requested.is_junction():
        raise ValueError("Managed workspace root must not be a symbolic link.")
    project = open_project(project_directory)
    saved = read_mirror_manifest(project.root)
    source = Path(source_directory).expanduser().resolve(strict=True)
    if not source.is_dir():
        raise NotADirectoryError(f"Choose a source folder: {source}")
    if source == project.root or source.is_relative_to(project.root):
        raise ValueError("The source must be outside the mirror workspace.")
    if saved["source_directory"] != str(source):
        raise ValueError("The source conflicts with saved mirror provenance.")
    plan = _plan_snapshot(project, source, project.root.parent, saved)
    from kilin.source_manifest import _reconcile_source_operation

    with _reconcile_source_operation(project, callback=on_organization):
        _synchronize_snapshot(project, source, plan, None)
    return open_project(project.root)


@dataclass(frozen=True)
class _MirrorPlan:
    """Record validated per-file mirror operations before any mutation.

    Attributes
    ----------
    previous: dict[str, object] | None
        Validated saved provenance, or None only during fresh creation.
    current: dict[str, object]
        Complete current inventory and original identity.
    copies: tuple[str, ...]
        Selected paths whose local bytes need creating or replacing.
    removed: tuple[str, ...]
        Previously owned paths no longer selected in the original.

    """

    previous: dict[str, object] | None
    current: dict[str, object]
    copies: tuple[str, ...]
    removed: tuple[str, ...]


def _mirror_target(
    snapshot: Path, relative: str, *, allow_directory: bool = False,
) -> Path:
    """Check a mirror destination without traversing linked directories.

    Parameters
    ----------
    snapshot: pathlib.Path
        Canonical managed source directory.
    relative: str
        Validated source-relative filename from a mirror inventory.
    allow_directory: bool, optional
        Permit an ordinary leaf directory during read-only preflight. The
        caller must establish that planned removals own all its contents.

    Returns
    -------
    pathlib.Path
        Missing, regular, or leaf-symlink target. An owned leaf symlink may
        be replaced or unlinked without accessing its external target.

    Raises
    ------
    ValueError
        If a parent is linked or not a directory, or the target is neither
        a regular file, a missing entry, nor a leaf symlink.

    """
    current = snapshot
    if (current.is_symlink() or current.is_junction()
            or not current.is_dir()):
        raise ValueError("Managed sources must be an ordinary directory.")
    parts = Path(relative).parts
    for part in parts[:-1]:
        current = current / part
        if current.is_symlink() or current.is_junction():
            raise ValueError(f"Mirror parent cannot be a link: {relative}")
        if current.exists() and not current.is_dir():
            raise ValueError(f"Mirror parent is not a folder: {relative}")
    target = current / parts[-1]
    directory = allow_directory and target.is_dir()
    if target.is_junction() or (
        target.exists() and not target.is_file() and not target.is_symlink()
        and not directory
    ):
        raise ValueError(f"Mirror destination is not a file: {relative}")
    return target


def _removable_mirror_directory(
    snapshot: Path, target: Path, removed: set[str],
) -> bool:
    """Check whether planned owned deletions will vacate a target folder.

    Parameters
    ----------
    snapshot: pathlib.Path
        Canonical managed source directory.
    target: pathlib.Path
        Ordinary directory occupying a newly selected original filename.
    removed: set[str]
        Previously tracked files scheduled for deletion.

    Returns
    -------
    bool
        True only when every file is a planned removal and each directory
        is an ancestor of a planned removal. Untracked empty folders block
        replacement just as untracked files do.

    """
    files = {snapshot / name for name in removed}
    directories = {parent for path in files for parent in path.parents
                   if parent.is_relative_to(snapshot) and parent != snapshot}
    pending = [target]
    while pending:
        directory = pending.pop()
        if directory not in directories:
            return False
        for path in directory.iterdir():
            if path.is_junction():
                return False
            if not path.is_symlink() and path.is_dir():
                pending.append(path)
            elif path not in files:
                return False
    return True


def _plan_snapshot(
    project: QAProject,
    source: Path,
    sandbox: Path,
    saved: dict[str, object] | None,
) -> _MirrorPlan:
    """Scan and validate all mirror operations without modifying anything.

    Parameters
    ----------
    project: QAProject
        New provisional or explicitly opened mirror project.
    source: pathlib.Path
        Original source directory.
    sandbox: pathlib.Path
        Workspace parent excluded when inside the original directory.
    saved: dict[str, object] | None
        Complete saved provenance, or None during reserved fresh creation.

    Returns
    -------
    _MirrorPlan
        Checked tracked-file changes and copied-content repairs.

    """
    snapshot = validate_project_sources(project.root, project.source)
    if saved is None and source_ownership(project.root) is not None:
        raise ValueError("New mirror already has source ownership metadata.")
    excludes = (".kilin_versions",)
    if sandbox.is_relative_to(source):
        excluded = project.root if sandbox == source else sandbox
        excludes += (excluded.relative_to(source).as_posix(),)
    report = scan_repository(
        source,
        extensions=project.profile.extensions,
        exclude_paths=excludes,
        max_file_bytes=project.profile.max_file_bytes,
    )
    current = validate_mirror_manifest({
        **build_repository_manifest(report),
        "source_directory": str(source),
    })
    previous_files = {} if saved is None else saved["files"]
    current_files = current["files"]
    removed = set(previous_files) - set(current_files)
    for relative in previous_files:
        _mirror_target(snapshot, relative)
    for relative in sorted(current_files):
        if any(parent.as_posix() in removed
               for parent in Path(relative).parents):
            # A checked, tracked file will be removed before its name is
            # used as a directory. Do not follow a replaced leaf symlink.
            continue
        target = _mirror_target(snapshot, relative, allow_directory=True)
        if target.is_dir() and not target.is_symlink():
            if not _removable_mirror_directory(snapshot, target, removed):
                raise ValueError(
                    f"Mirror destination is not a file: {relative}"
                )
            continue
        if relative not in previous_files and (
            target.exists() or target.is_symlink()
        ):
            raise ValueError(
                f"New mirror source conflicts with untracked file: {relative}"
            )
    # Scan completeness remains required, but untracked bytes never grant
    # ownership and need not be hashed to authorize tracked-file repairs.
    copied = _snapshot_content(
        snapshot, project.profile, set(previous_files) & set(current_files),
    )
    return _MirrorPlan(
        saved, current,
        tuple(name for name in sorted(current_files)
              if copied.get(name) != current_files[name]),
        tuple(sorted(removed)),
    )


def _snapshot_content(
    snapshot: Path, profile: ProjectProfile, tracked: set[str],
) -> dict[str, object]:
    """Hash only selected owned copies after a complete directory scan.

    Parameters
    ----------
    snapshot: pathlib.Path
        Canonical managed source directory.
    profile: ProjectProfile
        Current selected extensions and maximum file size.
    tracked: set[str]
        Owned paths still selected from the current original.

    Returns
    -------
    dict[str, object]
        Content records for present, selected, regular tracked files.

    """
    report = scan_repository(
        snapshot,
        extensions=profile.extensions,
        exclude_paths=(".kilin_versions",),
        max_file_bytes=profile.max_file_bytes,
    )
    report["selected_files"] = [
        name for name in report["selected_files"] if name in tracked
    ]
    return build_repository_manifest(report)["files"]


def _synchronize_snapshot(
    project: QAProject,
    source: Path,
    plan: _MirrorPlan,
    journal: _InitializationJournal | None,
) -> None:
    """Apply a validated mirror plan and preserve completed provenance.

    Parameters
    ----------
    project: QAProject
        New provisional or explicitly opened mirror project.
    source: pathlib.Path
        Validated original source directory.
    plan: _MirrorPlan
        Read-only scan, ownership, collision and integrity decisions.
    journal: _InitializationJournal | None
        Fresh-project rollback journal, or None during explicit updates.

    """
    snapshot = project.root / PROJECT_SOURCES_DIRECTORY
    manifest_path = project.root / "source_snapshot.json"
    if plan.previous is not None:
        if read_mirror_manifest(project.root) != plan.previous:
            raise ValueError("Mirror provenance changed; synchronize again.")
    elif journal is None or source_ownership(project.root) is not None:
        raise ValueError("Missing reserved mirror creation ownership.")
    previous = {} if plan.previous is None else plan.previous["files"]
    completed = dict(previous)
    current = plan.current["files"]
    for relative in set(current) - set(plan.copies):
        completed[relative] = current[relative]

    def persist() -> None:
        """Save the successful portion without claiming failed copies.

        """
        payload = {**plan.current, "files": completed}
        if payload == plan.previous:
            return
        if plan.previous is not None:
            if read_mirror_manifest(project.root) != plan.previous:
                raise ValueError("Mirror provenance changed during sync.")
        elif source_ownership(project.root) is not None:
            raise ValueError("Mirror ownership appeared during creation.")
        if journal is not None:
            journal.note(manifest_path)
        _write_json(manifest_path, payload)

    try:
        for relative in plan.removed:
            target = _mirror_target(snapshot, relative)
            target.unlink(missing_ok=True)
            completed.pop(relative)
            _remove_empty_directories(snapshot, (relative,))
        for relative in plan.copies:
            target = _mirror_target(snapshot, relative)
            if relative not in previous and (
                target.exists() or target.is_symlink()
            ):
                raise ValueError(
                    "New mirror source conflicts with untracked file: "
                    f"{relative}"
                )
            if journal is not None:
                journal.note(target)
            target.parent.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile(
                dir=target.parent, prefix=f".{target.name}.",
                suffix=".tmp", delete=False,
            ) as stream:
                temporary = Path(stream.name)
            try:
                original = _mirror_target(source, relative)
                if original.is_symlink():
                    raise ValueError(f"Original became a link: {relative}")
                shutil.copy2(original, temporary)
                copied = build_repository_manifest({
                    "repository": str(temporary.parent), "complete": True,
                    "selected_files": [temporary.name],
                })["files"][temporary.name]
                if copied != current[relative]:
                    raise OSError(f"Original changed during copy: {relative}")
                _mirror_target(snapshot, relative)
                if relative in previous:
                    temporary.replace(target)
                else:
                    # Publishing a new owned name must not overwrite an
                    # untracked file appearing after the collision check.
                    target.hardlink_to(temporary)
                completed[relative] = current[relative]
            finally:
                temporary.unlink(missing_ok=True)
    except BaseException as error:
        try:
            persist()
        except BaseException as failure:
            error.add_note(f"Mirror provenance update failed: {failure!r}")
        raise
    else:
        persist()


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
    The project and its real ``sources`` directory must already exist, and
    ``project.source`` must be exactly ``sources``. Alternative roots and
    linked sources are rejected without moving or changing files. The
    function validates every current core field, complete creation metadata,
    and any existing managed folders. It rejects links and nondirectories
    without creating missing folders or restoring templates. It loads no
    models. A pending creation marker is an error, not permission to finish
    or repair a partial project.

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
        reserved for read-only project inspection; it still validates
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
    source = validate_project_sources(root)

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


def _remove_empty_directories(root: Path, removed: tuple[str, ...]) -> None:
    """Prune empty parents of removed owned files, preserving other folders.

    Parameters
    ----------
    root: pathlib.Path
        Canonical source directory, which is never removed.
    removed: tuple[str, ...]
        Source-relative owned files successfully removed by this operation.

    Notes
    -----
    Only affected parents are considered, deepest first. Unrelated empty
    folders and nonempty parents are preserved. Cleanup failures are benign.

    """
    directories = {
        parent for name in removed for parent in (root / name).parents
        if parent != root and parent.is_relative_to(root)
    }
    for directory in sorted(
        directories, key=lambda path: len(path.parts), reverse=True,
    ):
        if directory.is_symlink() or directory.is_junction():
            continue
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

    source = _required(parser, "project", "source")
    if source != PROJECT_SOURCES_DIRECTORY:
        raise ValueError("project.source must be exactly 'sources'.")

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

    temperatures = {}
    for key in ("temperature", "thinking_temperature"):
        value = _float(parser, "generation", key)
        if not isfinite(value):
            raise ValueError(f"generation.{key} must be finite.")
        if value < 0:
            raise ValueError(f"generation.{key} cannot be negative.")
        if value > 2:
            raise ValueError(f"generation.{key} must not exceed 2.")
        temperatures[key] = value

    ocr_mode = parser.get("pdf", "ocr_mode", fallback="auto")
    if ocr_mode not in OCR_MODES:
        raise ValueError("pdf.ocr_mode must be off, auto, or force.")

    try:
        seed = parse_seed(parser.get("generation", "seed", fallback=None))
    except ValueError as error:
        raise ValueError(f"generation.seed is invalid. {error}") from error

    return ProjectProfile(
        ocr_mode=cast(OcrMode, ocr_mode),
        type_id=type_id,
        source=cast('Literal["sources"]', source),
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
        **temperatures,
        max_new_tokens=_optional_integer(
            parser,
            "generation",
            "max_new_tokens",
        ),
        block_unrequested_cjk=_boolean(
            parser, "generation", "block_unrequested_cjk",
        ),
        seed=seed,
    )


def _validate_pdf_policy(profile: ProjectProfile) -> None:
    """Reject forced recognition without validated local OCR resources.

    Parameters
    ----------
    profile: ProjectProfile
        Proposed project configuration.

    Notes
    -----
    Opening existing profiles does not check availability, so a saved
    force policy remains editable after the optional package is removed.
    Index preparation also checks availability before any forced OCR.

    """

    if (".pdf" in profile.extensions and profile.ocr_mode == "force"
            and not _ocr_available()):
        raise ValueError(
            "Forced PDF OCR requires the local OCR dependencies and models. "
            "Repair the KíLín installation or choose automatic or "
            "disabled OCR."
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
) -> ProjectCreationProvenance:
    """Read historical creation metadata without consulting the catalog.

    Parameters
    ----------
    parser: ConfigParser
        Existing project profile, already read without modifying files.

    Returns
    -------
    ProjectCreationProvenance
        Complete recorded identity required by every persisted project.

    Raises
    ------
    ValueError
        If the creation record is absent, incomplete, or malformed.

    Notes
    -----
    Historical versions need not equal the currently supported versions.
    Absent or invalid records are rejected without rewriting or replacing
    them with the active identity.

    """

    section = "metadata"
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
