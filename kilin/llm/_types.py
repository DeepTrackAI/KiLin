"""Describe immutable generation settings, model metadata, and results.

These records contain values only. Creating or inspecting them does not load
weights, import a model backend, or require a project or GUI. Configuration
updates return validated copies, so a running call retains its own snapshot.

Key Features
------------
- Validate native generation values without loading a model.
- Distinguish inherited token limits from an explicit remaining-context Auto.
- Retain immutable requested, resolved, and observed generation information.

Module Structure
----------------
``GenerationSettings`` validates configuration and produces updated copies.
``GenerationParameter`` describes the supported semantic schema.
``ModelSignature`` and ``ModelDescriptor`` carry identity and selection
information. ``GenerationResult`` holds output and per-call observations.

Examples
--------
>>> from kilin.llm import GenerationSettings
>>> configured = GenerationSettings(temperature=0.6, max_new_tokens=128)
>>> automatic = configured.updated({"max_new_tokens": None})
>>> configured.max_new_tokens, automatic.max_new_tokens
(128, None)

"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace

from ._sampling import SAMPLING_KEYS, normalize

from ._helpers import (
    _check_bool,
    _check_max_new_tokens,
    _check_temperature,
    _config_value,
    _freeze_mapping,
)

__all__ = [
    "GenerationParameter",
    "GenerationSettings",
    "GenerationResult",
    "ModelSignature",
    "ModelDescriptor",
]


@dataclass(frozen=True, slots=True)
class GenerationParameter:
    """Describe one supported generation parameter without backend imports.

    Parameters
    ----------
    name: str
        Configuration key accepted by the LLM.
    kind: str
        Value kind: ``boolean``, ``number``, or ``integer``.
    default: bool | float | int | None
        Class default, before instance configuration or call overrides.
    description: str
        Meaning of the parameter and any special values.
    minimum: float | int | None, optional
        Inclusive lower bound when applicable. Defaults to ``None``.
    nullable: bool, optional
        Whether ``None`` is a supported explicit value. Defaults to False.
    maximum: float | int | None, optional
        Inclusive upper bound when applicable. Defaults to ``None``.
    minimum_exclusive: bool, optional
        Whether the minimum itself is excluded. Defaults to False.
    group: str, optional
        Semantic settings group used by schema-driven editors. Defaults to
        ``Other generation settings``.

    Notes
    -----
    The schema describes semantics, validation and grouping, not GUI layout.
    Temperature is the native nonnegative value; project-standard temperature
    is resolved separately before a model call.

    """

    name: str
    kind: str
    default: bool | float | int | None
    description: str
    minimum: float | int | None = None
    nullable: bool = False
    maximum: float | int | None = None
    minimum_exclusive: bool = False
    group: str = "Other generation settings"


@dataclass(frozen=True, slots=True)
class GenerationSettings:
    """Hold validated instance defaults or one call's generation settings.

    Parameters
    ----------
    thinking: bool, optional
        Requested thinking value passed to a compatible template. It does not
        prove that a model can obey the request. Defaults to False.
    temperature: float, optional
        Finite nonnegative native sampling temperature. At zero, the model
        always takes the most probable token. Defaults to ``0.0``.
    max_new_tokens: int | None, optional
        Positive output-token limit, or ``None`` for remaining-context Auto.
        Defaults to ``None``.
    block_unrequested_cjk: bool, optional
        Suppress Chinese, Japanese and Korean script that the user did not
        ask for, as far as possible. Defaults to True.
    sampling: Mapping[str, object] | tuple, optional
        Sparse native sampling overrides. Omitted values inherit the backend
        and model defaults; use ``updated`` with flat sampling keys. Defaults
        to none.

    Raises
    ------
    ValueError
        If any value is invalid. Boolean values are not accepted as numbers.

    Notes
    -----
    A missing key in ``updated`` inherits its previous value. An explicit
    ``max_new_tokens=None`` requests Auto, even if the previous value was
    numeric. The effective numeric limit is resolved after prompt tokenization.

    """

    thinking: bool = False
    temperature: float = 0.0
    max_new_tokens: int | None = None
    block_unrequested_cjk: bool = True
    sampling: tuple[tuple[str, object], ...] = ()

    def __post_init__(self) -> None:
        """Validate all fields before exposing this immutable snapshot.

        """

        _check_bool(self.thinking, "thinking")
        object.__setattr__(
            self, "temperature", _check_temperature(self.temperature)
        )
        _check_max_new_tokens(self.max_new_tokens)
        _check_bool(self.block_unrequested_cjk, "block_unrequested_cjk")
        try:
            values = dict(self.sampling)
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid sampling settings.") from error
        object.__setattr__(
            self, "sampling", tuple(sorted(normalize(values).items()))
        )

    def to_dict(self) -> dict[str, object]:
        """Return a new mutable mapping of the configured values.

        Returns
        -------
        dict[str, object]
            Independent mapping suitable for configuration and trace records.

        """

        return {
            "thinking": self.thinking,
            "temperature": self.temperature,
            "max_new_tokens": self.max_new_tokens,
            "block_unrequested_cjk": self.block_unrequested_cjk,
            **dict(self.sampling),
        }

    def updated(self, settings: Mapping[str, object]) -> GenerationSettings:
        """Validate overrides and return a new independent settings record.

        Parameters
        ----------
        settings: Mapping[str, object]
            Supported settings to replace. Omitted keys inherit this record.

        Returns
        -------
        GenerationSettings
            New validated configuration; this record remains unchanged.

        Raises
        ------
        ValueError
            If the overrides are not a mapping, contain unknown keys, or
            contain invalid values.

        """

        if not isinstance(settings, Mapping):
            raise ValueError("Generation settings must be a mapping.")
        unknown = settings.keys() - self.to_dict().keys() - SAMPLING_KEYS
        if unknown:
            key = sorted(unknown, key=str)[0]
            raise ValueError(f"Unknown generation setting: {key}")
        sampling = dict(self.sampling)
        sampling.update({
            key: value for key, value in settings.items()
            if key in SAMPLING_KEYS
        })
        basic = {
            key: value for key, value in settings.items()
            if key not in SAMPLING_KEYS
        }
        return replace(self, sampling=sampling, **basic)


@dataclass(frozen=True, slots=True)
class ModelSignature:
    """Capture available identity and format evidence for class selection.

    Parameters
    ----------
    model_id: str
        Requested Hugging Face identifier or local directory.
    backend: str
        Selected execution backend.
    model_type: str | None, optional
        Model architecture family declared in configuration, when available.
    architectures: tuple[str, ...], optional
        Declared architecture names. Defaults to an empty tuple.
    chat_template: str | None, optional
        Selected tokenizer's template, or cached template metadata.
    requested_revision: str | None, optional
        Branch, tag, or commit requested by the caller.
    resolved_revision: str | None, optional
        Reliably identified loaded/cache commit; unknown remains ``None``.

    Notes
    -----
    A missing switch or architecture field is unknown evidence. It does not
    establish that a model never thinks or always thinks. All fields are
    immutable values, so signatures can be used without holding model weights.

    """

    model_id: str
    backend: str
    model_type: str | None = None
    architectures: tuple[str, ...] = ()
    chat_template: str | None = None
    requested_revision: str | None = None
    resolved_revision: str | None = None

    def __post_init__(self) -> None:
        """Copy architecture names so mutable input lists cannot leak in.

        """

        object.__setattr__(self, "architectures", tuple(self.architectures))


def _model_signature(
    config: object, chat_template: object, **identity: str | None,
) -> ModelSignature:
    """Read the format evidence about a model from its configuration.

    Parameters
    ----------
    config: object
        Configuration of a loaded model or from its files.
    chat_template: object
        Template of its tokenizer, if there is one.
    **identity: str | None
        Model, backend and revisions of the signature.

    Returns
    -------
    ModelSignature
        Evidence in which everything of another type counts as unknown.

    """

    model_type = _config_value(config, "model_type")
    architectures = _config_value(config, "architectures")
    return ModelSignature(
        model_type=model_type if isinstance(model_type, str) else None,
        architectures=tuple(
            value for value in architectures if isinstance(value, str)
        ) if isinstance(architectures, (list, tuple)) else (),
        chat_template=(
            chat_template if isinstance(chat_template, str) else None
        ),
        **identity,
    )


@dataclass(frozen=True, slots=True)
class ModelDescriptor:
    """Describe selection and parameters without retaining loaded weights.

    Parameters
    ----------
    signature: ModelSignature
        Metadata used to select an implementation.
    implementation: str
        Qualified name of the selected LLM class.
    selection_reason: str
        ``matched``, ``generic_no_match`` or ``generic_ambiguous``, or
        ``explicit`` for a class that the caller chose.
    parameters: tuple[GenerationParameter, ...]
        Parameters supported by the selected implementation.
    thinking_capability: str, optional
        Declared or detected thinking capability, otherwise ``unknown``.
    nonthinking_recommendations: tuple, optional
        Sparse family and exact-model profile for the nonthinking mode.
    thinking_recommendations: tuple, optional
        Sparse family and exact-model profile for the thinking mode.
    recommended_nonthinking_temperature: float | None, optional
        Advisory native temperature; not used to map the project scale.
    recommended_thinking_temperature: float | None, optional
        Advisory native thinking temperature, if reliably known.
    native_recommendations: tuple, optional
        Valid model-native sampling recommendations.
    sampling_diagnostics: tuple[str, ...], optional
        Diagnostics for rejected model-native metadata.
    vocabulary_size: int | None, optional
        Known vocabulary bound, or None until reliable metadata exists.

    """

    signature: ModelSignature
    implementation: str
    selection_reason: str
    parameters: tuple[GenerationParameter, ...]
    thinking_capability: str = "unknown"
    nonthinking_recommendations: tuple[tuple[str, object], ...] = ()
    thinking_recommendations: tuple[tuple[str, object], ...] = ()
    native_recommendations: tuple[tuple[str, object], ...] = ()
    sampling_diagnostics: tuple[str, ...] = ()
    recommended_nonthinking_temperature: float | None = None
    recommended_thinking_temperature: float | None = None
    vocabulary_size: int | None = None

    def __post_init__(self) -> None:
        """Retain a tuple rather than a caller-owned schema collection.

        """

        object.__setattr__(self, "parameters", tuple(self.parameters))
        for name in ("nonthinking_recommendations", "thinking_recommendations",
                     "native_recommendations"):
            object.__setattr__(
                self, name, _freeze_mapping(dict(getattr(self, name)))
            )
        object.__setattr__(
            self, "sampling_diagnostics", tuple(self.sampling_diagnostics)
        )


@dataclass(frozen=True, slots=True)
class GenerationResult:
    """Return one generation without storing conversation or mutable defaults.

    Parameters
    ----------
    text: str
        Generated response with surrounding whitespace removed.
    raw_text: str
        Decoded model output before whitespace normalization or display repair.
    finish_reason: str | None
        Backend termination reason, when available.
    thinking_observed: bool
        Whether the output contains thinking, the prompt opened it, or the
        call was stopped because thinking repeated itself.
    prompt_opens_thinking: bool
        Whether the prompt ends with a thinking opener and the output has no
        thinking delimiter.
    input_token_count: int
        Actual formatted prompt token count.
    output_token_count: int | None
        Generated token count, or a labeled fallback when available.
    output_token_count_source: str | None
        Source of the count; unavailable counts remain unknown.
    requested_settings: GenerationSettings
        Validated configured/per-call snapshot before Auto resolution.
    resolved_settings: GenerationSettings
        Snapshot with the actual numeric output budget.
    settings_sources: tuple[tuple[str, str], ...], optional
        Source labels for requested fields, separate from applied values.
    call_id: str | None, optional
        Trace correlation identifier for the call.
    generation_duration_ms: float, optional
        Time spent in backend generation. Defaults to ``0.0``.
    applied_settings: tuple[tuple[str, object], ...], optional
        Immutable native sampler and language-suppression observations.
    template_arguments: tuple[tuple[str, object], ...], optional
        Immutable controls actually passed to the template.
    model_signature: ModelSignature | None, optional
        Model identity and format evidence for this generation.
    implementation: str, optional
        Qualified name of the behavior implementation.
    selection_reason: str, optional
        Registry selection outcome or ``explicit`` for direct construction.
    sampling_diagnostics: tuple[str, ...], optional
        Diagnostics for unavailable or invalid model sampling recommendations.
    project_configuration: tuple, optional
        Standard temperature, effective mode and saved override provenance.
    repetition: tuple, optional
        Detection policy, phase, statistics and termination observations.

    Notes
    -----
    A result describes generated output; it does not assert that final-answer
    text is complete or correct, which callers have to check.
    Cancellation and callback/backend failures propagate instead of returning
    a successful result. Nested settings and source records are immutable.

    """

    text: str
    raw_text: str
    finish_reason: str | None
    thinking_observed: bool
    prompt_opens_thinking: bool
    input_token_count: int
    output_token_count: int | None
    output_token_count_source: str | None
    requested_settings: GenerationSettings
    resolved_settings: GenerationSettings
    settings_sources: tuple[tuple[str, str], ...] = ()
    call_id: str | None = None
    generation_duration_ms: float = 0.0
    applied_settings: tuple[tuple[str, object], ...] = ()
    template_arguments: tuple[tuple[str, object], ...] = ()
    model_signature: ModelSignature | None = None
    implementation: str = ""
    selection_reason: str = "explicit"
    sampling_diagnostics: tuple[str, ...] = ()
    project_configuration: tuple[tuple[str, object], ...] = ()
    repetition: tuple[tuple[str, object], ...] = ()

    def __post_init__(self) -> None:
        """Copy nested value records into immutable generation observations.

        """

        object.__setattr__(
            self, "sampling_diagnostics", tuple(self.sampling_diagnostics)
        )
        for name in (
            "settings_sources", "applied_settings", "template_arguments",
            "project_configuration", "repetition",
        ):
            value = _freeze_mapping(dict(getattr(self, name)))
            object.__setattr__(self, name, value)

    def project_configuration_record(self) -> dict[str, object]:
        """Return a detached JSON-compatible project configuration record.

        Returns
        -------
        dict[str, object]
            Project provenance with the saved key and diagnostic arrays
            restored to lists for strict conversation checkpoint validation.

        """

        record = dict(self.project_configuration)
        for name in ("saved_override_keys", "diagnostics"):
            if name in record:
                record[name] = list(record[name])
        return record

    def repetition_record(self) -> dict[str, object]:
        """Return detached JSON-compatible repetition diagnostics.

        Returns
        -------
        dict[str, object]
            Detection observations with the policy restored to a mapping
            and its sequences of pattern pairs restored to nested lists.

        """

        record = dict(self.repetition)
        if "policy" in record:
            policy = dict(record["policy"])
            for name in ("patterns", "answer_patterns"):
                if name in policy:
                    policy[name] = [list(pair) for pair in policy[name]]
            record["policy"] = policy
        return record
