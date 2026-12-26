"""Persist sparse, project-local LLM overrides independently of weights.

Each record is keyed by model identifier, selected backend and mode. Stored
values are explicit user choices, not copies of inherited defaults. Revision
changes leave the record intact; the selected runtime validates it anew.

Key Features
------------
- Inspect and edit settings without importing a native model backend.
- Preserve overrides for other models, backends and modes.
- Revalidate loaded-model constraints before using saved parameters.
- Atomically save/reset a sparse record under exclusive writer ownership.

Module Structure
----------------
``read_llm_settings`` reads the complete project-local document.
``read_llm_overrides`` selects one mode. ``write_llm_overrides`` validates
and replaces that record. ``resolve_overrides`` separates unsupported saved
values from active overrides and checks the actual runtime when available.

Examples
--------
>>> from kilin.llm import read_llm_settings
>>> read_llm_settings(None)
{}

"""

from __future__ import annotations

from collections.abc import Mapping
from hashlib import sha256
import json
from pathlib import Path

from kilin._json import unique_keys
from kilin._paths import is_linked
from kilin.atomic_writes import atomic_create_text, atomic_write_text
from kilin.conversation_ownership import ConversationFileLock
from kilin.trace_logging import NullTraceLogger, TraceSink

from ._helpers import _check_bool, _check_temperature
from ._sampling import DETECTION_DEFAULTS, defaults, normalize

__all__ = ["read_llm_settings", "read_llm_overrides", "write_llm_overrides"]

LLM_SETTINGS_FILE = "llm_settings.json"


def _path(root: str | Path, *, writing: bool = False) -> Path:
    """Locate the settings file of a project.

    Parameters
    ----------
    root: str | pathlib.Path
        Project directory.
    writing: bool, optional
        Also require a committed project profile, and a lock that is not a
        link. Defaults to False.

    Returns
    -------
    pathlib.Path
        Path of the file, which need not exist.

    Raises
    ------
    ValueError
        If the file or its lock is a link, or there is no project to write.

    """

    root = Path(root).resolve()
    if writing and not (root / "profile.ini").is_file():
        raise ValueError("LLM settings require an existing project.")
    path = root / LLM_SETTINGS_FILE
    if is_linked(path) or (path.exists() and not path.is_file()):
        raise ValueError(f"Invalid LLM settings file: {path}")
    if writing and is_linked(ConversationFileLock(path).lock_path):
        raise ValueError("Invalid LLM settings lock path.")
    return path


def _mode(thinking: bool) -> str:
    """Return the serialized identity for one explicitly selected mode.

    Parameters
    ----------
    thinking: bool
        Requested thinking mode.

    Returns
    -------
    str
        ``thinking`` or ``nonthinking``.

    """

    _check_bool(thinking, "thinking")
    return "thinking" if thinking else "nonthinking"


def _check_identity(model_id: str, backend: str) -> None:
    """Validate keys without requiring the model to exist or be cached.

    Parameters
    ----------
    model_id: str
        Stable model identifier.
    backend: str
        Selected native execution backend.

    Raises
    ------
    ValueError
        If the identifier is empty, or the backend is not ``mlx`` or
        ``torch``.

    """

    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Enter a model identifier.")
    if backend not in ("mlx", "torch"):
        raise ValueError("LLM settings require a selected backend.")


def read_llm_settings(root: str | Path | None) -> dict:
    """Read all saved overrides without loading any model.

    Parameters
    ----------
    root: str | pathlib.Path | None
        Existing project directory, or None for an unsaved project.

    Returns
    -------
    dict
        Nested model/backend/mode mappings. Missing files mean no overrides.
        Unknown or invalid saved parameter values are preserved for review.

    Raises
    ------
    ValueError
        If the document structure or identity keys are malformed.

    """

    if root is None:
        return {}
    path = _path(root)
    try:
        data = json.loads(path.read_text(encoding="utf-8"),
                          object_pairs_hook=unique_keys(path.name))
    except FileNotFoundError:
        return {}
    return _validate_document(data)


def _validate_document(data: object) -> dict:
    """Check nested identity records without changing saved values.

    Parameters
    ----------
    data: object
        Parsed JSON document or caller-supplied creation settings.

    Returns
    -------
    dict
        Structurally validated document.

    Raises
    ------
    ValueError
        If its structure or one of its keys is invalid.

    """

    if not isinstance(data, dict):
        raise ValueError("LLM settings must be a JSON object.")
    for model_id, backends in data.items():
        if not isinstance(backends, dict):
            raise ValueError("LLM model settings must be an object.")
        for backend, modes in backends.items():
            _check_identity(model_id, backend)
            if not isinstance(modes, dict) or modes.keys() - {
                "thinking", "nonthinking",
            }:
                raise ValueError("Invalid LLM settings mode.")
            for values in modes.values():
                if not isinstance(values, dict):
                    raise ValueError(
                        "LLM parameter overrides must be an object."
                    )
    return data


def read_llm_overrides(
    root: str | Path | None, model_id: str, backend: str, thinking: bool,
) -> dict:
    """Return the sparse override record for one model, backend and mode.

    Parameters
    ----------
    root: str | pathlib.Path | None
        Existing project directory or an unsaved project.
    model_id: str
        Stable model identifier, independent of revision.
    backend: str
        Selected backend.
    thinking: bool
        Selected sampling mode.

    Returns
    -------
    dict
        Independent copy of the explicitly configured values.

    Raises
    ------
    ValueError
        If the identity or the saved document is invalid.

    """

    _check_identity(model_id, backend)
    return read_llm_settings(root).get(model_id, {}).get(
        backend, {}
    ).get(_mode(thinking), {})


def resolve_overrides(
    values: Mapping[str, object], backend: str, *,
    vocabulary_size: int | None = None,
) -> tuple[dict, tuple[str, ...]]:
    """Validate supported saved values and report unsupported ones.

    Parameters
    ----------
    values: Mapping[str, object]
        Explicit sparse settings from one saved record.
    backend: str
        Selected native backend.
    vocabulary_size: int | None, optional
        Actual loaded vocabulary limit, if available.

    Returns
    -------
    tuple[dict, tuple[str, ...]]
        Valid supported values and diagnostics for inactive unknown settings.

    Raises
    ------
    ValueError
        If a supported value is invalid. No automatic repair is performed.

    """

    checked = {}
    diagnostics = []
    supported = defaults(backend).keys() | DETECTION_DEFAULTS.keys()
    for key, value in values.items():
        if key == "native_temperature":
            checked[key] = _check_temperature(value)
        elif key == "block_unrequested_cjk":
            checked[key] = _check_bool(value, key)
        elif key in supported:
            checked.update(normalize(
                {key: value}, backend, vocabulary_size=vocabulary_size,
            ))
        else:
            diagnostics.append(f"Inactive unsupported saved override: {key}")
    return checked, tuple(diagnostics)


def override_revision(values: Mapping[str, object]) -> str:
    """Identify the exact sparse record, including absence and value type.

    Parameters
    ----------
    values: Mapping[str, object]
        JSON-compatible saved override record.

    Returns
    -------
    str
        Digest of its deterministic JSON representation.

    """

    serialized = json.dumps(dict(values), sort_keys=True, ensure_ascii=True)
    return sha256(serialized.encode("utf-8")).hexdigest()


def write_llm_overrides(
    root: str | Path, model_id: str, backend: str, thinking: bool,
    values: Mapping[str, object], *, trace: TraceSink | None = None,
    expected_revision: str | None = None,
    vocabulary_size: int | None = None,
) -> None:
    """Atomically replace one mode's sparse record, or reset it with {}.

    Parameters
    ----------
    root: str | pathlib.Path
        Existing project directory.
    model_id: str
        Stable model identifier.
    backend: str
        Selected backend, mlx or torch.
    thinking: bool
        Mode to edit independently of the current answer preference.
    values: Mapping[str, object]
        Complete sparse record to save; omitted keys inherit defaults.
    trace: TraceSink | None, optional
        Project configuration event sink.
    expected_revision: str | None, optional
        Digest of the previous sparse record required by an editor save.
    vocabulary_size: int | None, optional
        Known vocabulary bound, if available during inspection.

    Raises
    ------
    ValueError
        If the project, the identity or a value is invalid, or the record is
        not the one that the editor read.
    ConversationLockedError
        If another process is writing the file.
    OSError
        If the file cannot be read or written.

    Notes
    -----
    Unsupported entries already present can be retained unchanged or removed,
    but new unsupported overrides are rejected. Validation here is metadata-
    only; actual vocabulary-dependent constraints are checked on inference.
    A separate event preserves changes in override presence, including null
    versus absent. Trace failure does not roll back a completed save.

    """

    _check_identity(model_id, backend)
    mode = _mode(thinking)
    if not isinstance(values, Mapping):
        raise ValueError("LLM overrides must be a mapping.")
    path = _path(root, writing=True)
    with ConversationFileLock(path):
        data = read_llm_settings(root)
        before = data.get(model_id, {}).get(backend, {}).get(mode, {})
        if (expected_revision is not None
                and override_revision(before) != expected_revision):
            raise ValueError("Model settings changed. Refresh before saving.")
        checked, diagnostics = resolve_overrides(
            values, backend, vocabulary_size=vocabulary_size,
        )
        for key in values.keys() - checked.keys():
            if (key not in before or override_revision({key: values[key]})
                    != override_revision({key: before[key]})):
                raise ValueError(f"Unsupported sampling setting: {key}")
            checked[key] = before[key]
        if override_revision(before) == override_revision(checked):
            return
        modes = data.setdefault(model_id, {}).setdefault(backend, {})
        if checked:
            modes[mode] = checked
        else:
            modes.pop(mode, None)
        if not modes:
            data[model_id].pop(backend, None)
        if not data[model_id]:
            del data[model_id]
        atomic_write_text(path, json.dumps(
            data, sort_keys=True, indent=2, allow_nan=False,
        ) + "\n")
    sink = trace if trace is not None else NullTraceLogger()
    sink.emit(
        "project.llm_settings.changed", component="llm",
        data={"model_id": model_id, "backend": backend, "mode": mode,
              "before": before, "after": checked,
              "diagnostics": list(diagnostics), "path": str(path)},
    )


def validate_initial_overrides(data: object) -> dict:
    """Validate new records without loading a model or writing any files.

    Parameters
    ----------
    data: object
        Sparse model/backend/mode records for a new project.

    Returns
    -------
    dict
        Validated sparse records, excluding empty records.

    Raises
    ------
    ValueError
        If the document or a value is invalid, or a setting is not supported.

    """

    result = {}
    for model_id, backends in _validate_document(data).items():
        for backend, modes in backends.items():
            for mode, values in modes.items():
                checked, diagnostics = resolve_overrides(values, backend)
                if diagnostics:
                    raise ValueError(diagnostics[0])
                if checked:
                    result.setdefault(model_id, {}).setdefault(
                        backend, {}
                    )[mode] = checked
    return result


def initialize_llm_settings(root: str | Path, data: object) -> None:
    """Publish explicitly requested initial overrides in a new project.

    Parameters
    ----------
    root: str | pathlib.Path
        Newly created project, before any model is loaded.
    data: object
        Sparse initial overrides; all records are validated before writing.
        Nothing is written if there are none.

    Raises
    ------
    ValueError
        If the project or a record is invalid.
    FileExistsError
        If the project already has model settings.

    """

    checked = validate_initial_overrides(data)
    if not checked:
        return
    path = _path(root, writing=True)
    with ConversationFileLock(path):
        if path.exists():
            raise FileExistsError(f"LLM settings already exist: {path}")
        atomic_create_text(path, json.dumps(
            checked, sort_keys=True, indent=2, allow_nan=False,
        ) + "\n")
