"""Inspect one model's project sampling record without executing inference.

The editor consumes the same schema and sampling-default resolver as the
runtime. Saved records remain sparse and invalid entries remain inspectable.
The preview describes a configuration, not an observed generation.

Key Features
------------
- Inspect cached or already-loaded model metadata without loading weights.
- Distinguish inherited values, overrides, inactive and invalid settings.
- Supply a stable record revision for optimistic editor saves.

Module Structure
----------------
``inspect_llm_settings`` assembles a mode-specific configuration preview.
``apply_editor_edits`` merges the changes of an editor into a saved record.
The record revision identifies the exact sparse record, including presence.

Examples
--------
>>> from kilin.llm._preferences import override_revision
>>> override_revision({}) == override_revision({"seed": None})
False

"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, replace
import re

from ._core import LLM
from ._helpers import _check_bool
from ._preferences import override_revision, resolve_overrides
from ._registry import describe_llm, _registry_or_default
from ._sampling import DETECTION_DEFAULTS, active_sampling, normalize
from ._types import GenerationSettings

__all__ = ["inspect_llm_settings"]


def inspect_llm_settings(
    model_id: str, backend: str, thinking: bool,
    standard_temperature: float, overrides: Mapping[str, object], *,
    llm: LLM | None = None,
    instance_settings: GenerationSettings | None = None,
) -> dict:
    """Describe inherited, configured and active native settings for a mode.

    Parameters
    ----------
    model_id: str
        Selected model identity.
    backend: str
        Selected execution backend.
    thinking: bool
        Record to inspect, independently of the project's current mode.
    standard_temperature: float
        Project-standard temperature for the inspected mode.
    overrides: Mapping[str, object]
        Sparse saved values, including any invalid or unsupported entries.
    llm: LLM | None, optional
        Matching already-loaded instance. None inspects cached files only.
    instance_settings: GenerationSettings | None, optional
        Current configured settings of the borrowing conversation, if known.

    Returns
    -------
    dict
        Model metadata, schema-driven rows, diagnostics and record revision.
        Activity is conditional on the selected mode and native temperature;
        actual applied settings require a generation observation.

    Raises
    ------
    ValueError
        If the identity, the mode or the temperature is invalid, or the
        loaded instance is another model.

    """

    _check_bool(thinking, "thinking")
    if llm is not None:
        if llm.closed or (llm.model_id, llm.backend) != (model_id, backend):
            raise ValueError("Loaded model does not match the editor.")
        descriptor = llm.descriptor
        implementation = type(llm)
        instance = instance_settings or llm.settings
        native_sources = llm.native_recommendation_sources
    else:
        descriptor = describe_llm(model_id, backend=backend)
        implementation, _ = _registry_or_default(None).select(
            descriptor.signature
        )
        instance = instance_settings or GenerationSettings()
        native_sources = dict.fromkeys(
            dict(descriptor.native_recommendations), "model_native"
        )
    signature = descriptor.signature
    standard = LLM.map_temperature(standard_temperature, thinking)
    native_temperature = implementation.map_temperature(standard, thinking)
    effective_mode = implementation.sampling_mode(signature, thinking)
    inherited, origins, diagnostics = implementation.resolve_sampling_defaults(
        signature, thinking, dict(descriptor.native_recommendations),
        native_sources, vocabulary_size=descriptor.vocabulary_size,
    )
    recommendations = dict(inherited)
    recommendation_origins = dict(origins)
    configured = normalize(
        dict(instance.sampling), backend,
        vocabulary_size=descriptor.vocabulary_size,
    )
    inherited.update(configured)
    origins.update(dict.fromkeys(configured, "instance"))
    inherited["block_unrequested_cjk"] = instance.block_unrequested_cjk
    origins["block_unrequested_cjk"] = (
        "instance" if llm is not None or instance_settings is not None
        else "class_default"
    )
    inherited["native_temperature"] = native_temperature
    origins["native_temperature"] = "project"
    recommendations["block_unrequested_cjk"] = True
    recommendation_origins["block_unrequested_cjk"] = "class_default"
    recommendations["native_temperature"] = (
        descriptor.recommended_thinking_temperature if thinking else
        descriptor.recommended_nonthinking_temperature
    )
    recommendation_origins["native_temperature"] = "advisory"
    # Only model-specific parameters are editable here. Project controls
    # retain ownership of thinking, standard temperature and token budget.
    schemas = {}
    for parameter in descriptor.parameters:
        if parameter.name in ("thinking", "max_new_tokens"):
            continue
        if parameter.name == "temperature":
            parameter = replace(parameter, name="native_temperature")
        schemas[parameter.name] = parameter
    checked = {}
    errors = {}
    for key, value in overrides.items():
        if key not in schemas:
            continue
        try:
            accepted, _ = resolve_overrides(
                {key: value}, backend,
                vocabulary_size=descriptor.vocabulary_size,
            )
            checked.update(accepted)
        except ValueError as error:
            errors[key] = str(error)
    effective = {**inherited, **checked}
    active = active_sampling(effective, backend,
                             effective["native_temperature"])
    rows = []
    groups = ("Sampling", "Penalties", "Other generation settings")
    order = sorted(schemas, key=lambda key: (
        groups.index(schemas[key].group)
        if schemas[key].group in groups else len(groups)
    ))
    for key in order:
        parameter = schemas[key]
        value = overrides.get(key, inherited.get(key, parameter.default))
        if key in errors:
            value = repr(value)
        recommended = recommendations.get(key)
        baseline = inherited.get(key, parameter.default)
        applied = effective.get(key, baseline)
        schema = asdict(parameter)
        if (key == "top_k" and backend == "mlx"
                and descriptor.vocabulary_size is not None):
            schema["maximum"] = max(0, descriptor.vocabulary_size - 1)
        if parameter.kind == "integer":
            # Text keeps 64-bit seeds exact, which JavaScript numbers do not.
            value, recommended, baseline, applied = (
                str(item) if type(item) is int else item
                for item in (value, recommended, baseline, applied)
            )
            for bound in ("minimum", "maximum", "default"):
                if type(schema[bound]) is int:
                    schema[bound] = str(schema[bound])
        is_active = (key in active or key == "native_temperature"
                     or (key in DETECTION_DEFAULTS and bool(applied))
                     or (key == "block_unrequested_cjk" and bool(applied)))
        rows.append({
            **schema, "value": value, "inherited": baseline,
            "recommended": recommended,
            "recommendation_source": recommendation_origins.get(key),
            "effective": applied if key not in errors else None,
            "source": "project_override" if key in overrides else
            origins.get(key, "class_default"),
            "overridden": key in overrides,
            "active": effective_mode == thinking and is_active
            and key not in errors,
            "activity": (
                "invalid" if key in errors else
                "inactive" if effective_mode != thinking or not is_active else
                "conditional" if key in DETECTION_DEFAULTS or
                key == "block_unrequested_cjk" else
                "active"
            ),
            "error": errors.get(key), "supported": True,
        })
    for key in sorted(overrides.keys() - schemas.keys()):
        rows.append({
            "name": key, "value": repr(overrides[key]),
            "supported": False, "overridden": True, "active": False,
            "error": "Unsupported saved override; remove or retain it.",
        })
    return {
        "model_id": model_id, "backend": backend, "thinking": thinking,
        "implementation": descriptor.implementation,
        "selection_reason": descriptor.selection_reason,
        "thinking_capability": descriptor.thinking_capability,
        "model_type": signature.model_type,
        "revision": signature.resolved_revision,
        "loaded": llm is not None,
        "metadata_known": bool(signature.model_type or
                               signature.architectures),
        "mode_active": effective_mode == thinking,
        "standard_temperature": standard,
        "vocabulary_size": descriptor.vocabulary_size,
        "record_revision": override_revision(overrides),
        "parameters": rows,
        "diagnostics": [*descriptor.sampling_diagnostics, *diagnostics],
    }


def apply_editor_edits(
    previous: Mapping[str, object], parameters: list[dict],
    changes: object, remove: object,
) -> dict:
    """Merge explicit editor edits without round-tripping untouched values.

    Parameters
    ----------
    previous: Mapping[str, object]
        Exact sparse record read by the core.
    parameters: list[dict]
        Current schema rows, including unsupported saved entries.
    changes: object
        Explicit replacements. Integer inputs are decimal strings, so even
        seeds above the JavaScript safe integer limit remain exact.
    remove: object
        List of keys whose saved overrides should be removed.

    Returns
    -------
    dict
        Prospective sparse record for ordinary core validation and saving.

    Raises
    ------
    ValueError
        If the edits are malformed, name an unsupported setting, or reset
        one that is not saved.

    """

    if (not isinstance(changes, dict) or not isinstance(remove, list)
            or any(not isinstance(key, str) for key in remove)
            or changes.keys() & set(remove)):
        raise ValueError("Invalid model settings edits.")
    rows = {row["name"]: row for row in parameters}
    if set(remove) - previous.keys():
        raise ValueError("Cannot reset an override that does not exist.")
    result = {key: value for key, value in previous.items()
              if key not in remove}
    for key, value in changes.items():
        row = rows.get(key)
        if row is None or not row["supported"]:
            raise ValueError(f"Unsupported sampling setting: {key}")
        if row["kind"] == "integer" and value is not None:
            if (not isinstance(value, str)
                    or not re.fullmatch(r"[0-9]+", value)):
                raise ValueError(f"Enter an integer for {key}.")
            value = int(value)
        result[key] = value
    return result
