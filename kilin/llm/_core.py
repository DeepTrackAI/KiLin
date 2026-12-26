"""Provide independent LLM generation with immutable per-call configuration.

An LLM owns loaded resources and configured defaults, but no conversation
history or mutable last-call state. Callers supply messages and execution
services explicitly. The same loaded LLM can therefore serve several
independent conversations sequentially without duplicating model weights.

Key Features
------------
- Resolve immutable defaults and overrides separately for every generation.
- Return structured output without storing conversation or last-call state.
- Preserve call-specific tracing, usage, cancellation, and completion evidence.
- Reject overlapping generation and cleanup of an active runtime.

Module Structure
----------------
``LLM`` orchestrates validation, prompt preparation, backend calls, results,
and cleanup. ``GenericLLM`` uses tokenizer behavior without specialization.
``_checked_messages`` validates explicit input messages independently of any
conversation wrapper. Backend execution and behavior selection live in their
respective sibling modules.

Examples
--------
Inspect supported settings without constructing a loaded LLM:

>>> from kilin.llm import GenericLLM
>>> parameter = GenericLLM.parameter_schema()[0]
>>> parameter.name, parameter.default
('thinking', False)

"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass, replace
from threading import Lock
from time import perf_counter
from typing import ClassVar, Final

from kilin.languages import MESSAGES
from kilin._model_completion import (
    GenerationCancelled,
    IncompleteModelResponse,
    extract_thinking,
)
from kilin.runtime import Backend, choose_backend
from kilin.trace_logging import (
    TRACE_EVENT_LLM_CALL_INPUT,
    TRACE_EVENT_LLM_CALL_OUTPUT,
    NullTraceLogger,
    TraceSink,
)

from ._backends import (
    BackendResult, BackendRuntime, CallState, load_backend,
)
from ._helpers import (
    _allows_cjk,
    _check_bool,
    _check_temperature,
    _freeze_mapping,
    _text_token_count,
)
from ._repetition import (
    RepetitionMonitor, RepetitionPolicy, thinking_markers,
)
from ._sampling import (
    DETECTION_DEFAULTS, active_sampling, defaults, definitions, normalize,
)
from ._types import (
    GenerationParameter,
    GenerationResult,
    GenerationSettings,
    ModelDescriptor,
    ModelSignature,
)

__all__ = ["LLM", "GenericLLM"]

_TEXTS: Final = MESSAGES.incomplete_answers


@dataclass(frozen=True, slots=True)
class _CompactContextPreflight:
    """Actual template comparison without generation or usage accounting.

    Attributes
    ----------
    reason: str
        Admission result; only accepted permits the optional input.
    baseline_tokens: int | None
        Full baseline template token count, if available.
    candidate_tokens: int | None
        Full candidate template token count, if available.

    """

    reason: str
    baseline_tokens: int | None = None
    candidate_tokens: int | None = None


class LLM:
    """Own a loaded language model independently of conversation state.

    Parameters
    ----------
    model_id: str
        Hugging Face identifier or local model directory.
    backend: "auto" | "mlx" | "torch", optional
        Execution backend. Auto, the default, takes the one that suits this
        computer.
    thinking: bool, optional
        Default requested thinking mode. Defaults to False.
    temperature: float, optional
        Default native sampling temperature. Defaults to ``0.0``.
    max_new_tokens: int | None, optional
        Output limit, or ``None``, the default, for remaining-context Auto.
    allow_download: bool, optional
        Whether missing model files may be downloaded. Defaults to True.
    revision: str | None, optional
        Optional requested model revision.
    trace: TraceSink | None, optional
        Loading trace only. Every generation supplies its own trace sink.
    block_unrequested_cjk: bool, optional
        Whether to suppress Chinese, Japanese and Korean script that the
        user did not ask for, as far as possible. Defaults to True.
    **sampling: object
        Explicit native sampling overrides supported by the selected backend.
    _runtime: BackendRuntime | None, optional
        Internal ownership transfer from the factory; skips duplicate loading.

    Notes
    -----
    Use ``create_llm`` for registered behavior selection. Explicit construction
    chooses this class directly. Subclasses can override ``matches``,
    ``parameter_schema``, and ``template_arguments`` for supported formats.
    Generation is serialized by rejection of overlapping calls; weights are
    reusable but no concurrent-inference guarantee is made.

    """

    thinking_capability: ClassVar[str] = "unknown"
    # A family may specialize the deterministic thresholds without changing
    # the adapters, settings schema, or conversation orchestration.
    repetition_policy: ClassVar[RepetitionPolicy] = RepetitionPolicy()

    def __init__(
        self,
        model_id: str,
        *,
        backend: Backend = "auto",
        thinking: bool = False,
        temperature: float = 0.0,
        max_new_tokens: int | None = None,
        allow_download: bool = True,
        revision: str | None = None,
        trace: TraceSink | None = None,
        block_unrequested_cjk: bool = True,
        _runtime: BackendRuntime | None = None,
        **sampling: object,
    ) -> None:
        """Validate defaults and load or take ownership of one runtime.

        Parameters
        ----------
        model_id: str
            Model identifier or directory.
        backend: "auto" | "mlx" | "torch", optional
            Execution backend. Defaults to auto.
        thinking: bool, optional
            Default thinking request. Defaults to False.
        temperature: float, optional
            Default native temperature. Defaults to zero.
        max_new_tokens: int | None, optional
            Default output limit; None selects Auto.
        allow_download: bool, optional
            Whether loading may download files. Defaults to True.
        revision: str | None, optional
            Requested model revision.
        trace: TraceSink | None, optional
            Loading-operation trace sink only.
        block_unrequested_cjk: bool, optional
            Default language safeguard. Defaults to True.
        _runtime: BackendRuntime | None, optional
            Factory-owned loaded runtime transferred to this instance.
        **sampling: object
            Explicit native sampling overrides, validated before loading.

        Raises
        ------
        ValueError
            If a value is invalid, or the runtime is that of another model.

        """

        selected = choose_backend(backend)
        if not isinstance(model_id, str) or not model_id.strip():
            raise ValueError(
                "Enter a Hugging Face model ID or local model path."
            )
        _check_bool(allow_download, "allow_download")
        self._settings = GenerationSettings(
            thinking, temperature, max_new_tokens, block_unrequested_cjk,
            sampling=normalize(sampling, selected),
        )
        self._generation_lock = Lock()
        self.selection_reason = "explicit"
        if _runtime is not None:
            if (
                _runtime.model_id != model_id
                or _runtime.backend != selected
            ):
                raise ValueError("Loaded runtime does not match the model.")
            self._runtime = _runtime
        else:
            self._runtime = load_backend(
                model_id, selected, allow_download=allow_download,
                revision=revision, trace=trace,
            )
        try:
            self.validate_generation(self._settings)
        except BaseException as error:
            if _runtime is None:
                try:
                    self._runtime.close()
                except Exception as cleanup_error:
                    error.add_note(
                        f"Model cleanup also failed: {cleanup_error}"
                    )
            raise

    @property
    def settings(self) -> GenerationSettings:
        """Return the immutable configured defaults for future calls.

        Returns
        -------
        GenerationSettings
            Current instance configuration, independent of resolved results.

        """

        return self._settings

    @property
    def model_id(self) -> str:
        """Return the requested model identifier.

        Returns
        -------
        str
            Hugging Face identifier or local path.

        """

        return self._runtime.model_id

    @property
    def backend(self) -> str:
        """Return the selected execution backend.

        Returns
        -------
        str
            ``mlx`` or ``torch``.

        """

        return self._runtime.backend

    @property
    def device(self) -> str:
        """Return the runtime's selected device.

        Returns
        -------
        str
            Device identifier reported by the loader.

        """

        return self._runtime.device

    @property
    def model_source(self) -> str:
        """Return the actual identifier or snapshot passed to the loader.

        Returns
        -------
        str
            Loader source, separate from the requested model identifier.

        """

        return self._runtime.model_source

    @property
    def closed(self) -> bool:
        """Return whether the loaded model is unavailable for generation.

        Returns
        -------
        bool
            True after explicit resource cleanup.

        """

        return self._runtime.closed

    @property
    def signature(self) -> ModelSignature:
        """Return immutable metadata from the loaded runtime.

        Returns
        -------
        ModelSignature
            Available identity and format evidence.

        """

        return self._runtime.signature

    @property
    def descriptor(self) -> ModelDescriptor:
        """Describe the selected behavior, capability, and parameter schema.

        Returns
        -------
        ModelDescriptor
            Immutable descriptor without references to model weights.

        """

        return self._describe(
            self.signature, self.selection_reason,
            self._runtime.native_sampling, self.sampling_diagnostics,
            self._runtime.vocabulary_size,
        )

    @classmethod
    def _describe(
        cls, signature: ModelSignature, selection_reason: str,
        native_sampling: Mapping[str, object], diagnostics: tuple[str, ...],
        vocabulary_size: int | None,
    ) -> ModelDescriptor:
        """Describe this class for a loaded or a cached model.

        Parameters
        ----------
        signature: ModelSignature
            Identity and format evidence of the model.
        selection_reason: str
            Why this class was chosen.
        native_sampling: Mapping[str, object]
            Valid sampling recommendations in the model's own files.
        diagnostics: tuple[str, ...]
            What was ignored or unavailable in them.
        vocabulary_size: int | None
            Known vocabulary bound of the model.

        Returns
        -------
        ModelDescriptor
            Immutable descriptor without references to model weights.

        """

        nonthinking, thinking = (
            tuple(sorted(cls.recommended_parameters(signature, mode).items()))
            for mode in (False, True)
        )
        return ModelDescriptor(
            signature, f"{cls.__module__}.{cls.__qualname__}",
            selection_reason, cls.parameter_schema(signature.backend),
            cls.capability(signature), nonthinking, thinking,
            native_recommendations=tuple(sorted(native_sampling.items())),
            sampling_diagnostics=diagnostics,
            vocabulary_size=vocabulary_size,
            recommended_nonthinking_temperature=(
                cls.advisory_temperature(signature, False)
            ),
            recommended_thinking_temperature=(
                cls.advisory_temperature(signature, True)
            ),
        )

    @classmethod
    def matches(cls, signature: ModelSignature) -> bool:
        """Declare whether a specialization recognizes reliable evidence.

        Parameters
        ----------
        signature: ModelSignature
            Available model and tokenizer metadata.

        Returns
        -------
        bool
            False for the base implementation; specializations override this.

        """

        return False

    @classmethod
    def capability(cls, signature: ModelSignature) -> str:
        """Resolve declared or metadata-detected thinking control.

        Parameters
        ----------
        signature: ModelSignature
            Actual or locally cached model metadata.

        Returns
        -------
        str
            Declared capability, detected switch, or unknown.

        """

        from ._profiles import thinking_switch

        if cls.thinking_capability != "unknown":
            return cls.thinking_capability
        if thinking_switch(signature.chat_template) is True:
            return "controllable"
        return "unknown"

    @classmethod
    def sampling_mode(cls, signature: ModelSignature, thinking: bool) -> bool:
        """Select the profile mode, without changing the saved request.

        Parameters
        ----------
        signature: ModelSignature
            Available model architecture and template evidence.
        thinking: bool
            Requested thinking mode.

        Returns
        -------
        bool
            Mode in which the model answers. It differs from the request if
            the model always or never thinks.

        """

        capability = cls.capability(signature)
        if capability == "always_thinking":
            return True
        if capability == "nonthinking_only":
            return False
        return thinking

    @classmethod
    def map_temperature(cls, standard: float, thinking: bool) -> float:
        """Map a project-standard temperature to a native value.

        Parameters
        ----------
        standard: float
            Finite project temperature between zero and two.
        thinking: bool
            Effective sampling mode.

        Returns
        -------
        float
            Native temperature. The default uses the identity mapping.

        Raises
        ------
        ValueError
            If the temperature is outside of this range.

        """

        standard = _check_temperature(standard)
        if standard > 2:
            raise ValueError("Standard temperature must not exceed 2.")
        return standard

    @classmethod
    def recommended_native_temperature(cls, thinking: bool) -> float | None:
        """Return a published native temperature without applying it.

        Parameters
        ----------
        thinking: bool
            Effective requested mode.

        Returns
        -------
        float | None
            Advisory native recommendation, if available.

        """

        return None

    @classmethod
    def advisory_temperature(
        cls, signature: ModelSignature, thinking: bool,
    ) -> float | None:
        """Expose a recommendation only with reliable mode evidence.

        Parameters
        ----------
        signature: ModelSignature
            Model metadata supporting mode selection.
        thinking: bool
            Requested thinking mode.

        Returns
        -------
        float | None
            Recommendation for the effective mode, or None if unknown.

        """

        if cls.capability(signature) == "unknown":
            return None
        return cls.recommended_native_temperature(
            cls.sampling_mode(signature, thinking)
        )

    @classmethod
    def recommended_sampling(cls, thinking: bool, backend: str) -> dict:
        """Return sparse family recommendations before explicit overrides.

        Parameters
        ----------
        thinking: bool
            Effective thinking mode.
        backend: str
            Selected native execution backend.

        Returns
        -------
        dict
            Native sampling values by name. The default is empty.

        """

        return {}

    @classmethod
    def model_recommendations(
        cls, signature: ModelSignature, thinking: bool,
    ) -> dict:
        """Return sparse exact-model profile recommendations.

        The default is empty; specialized classes may supply exact
        model/backend/mode profiles when supported by evidence.

        Parameters
        ----------
        signature: ModelSignature
            Available model identity, architecture and backend.
        thinking: bool
            Effective thinking mode.

        Returns
        -------
        dict
            Native sampling values by name.

        """

        return {}

    @classmethod
    def recommended_parameters(
        cls, signature: ModelSignature, thinking: bool,
    ) -> dict:
        """Resolve family and model profiles from reliable mode evidence.

        Parameters
        ----------
        signature: ModelSignature
            Available model architecture and template evidence.
        thinking: bool
            Requested thinking mode.

        Returns
        -------
        dict
            Native sampling values by name. Empty if it is unknown whether
            the model can switch its thinking.

        """

        if cls.capability(signature) == "unknown":
            return {}
        mode = cls.sampling_mode(signature, thinking)
        return {
            **cls.recommended_sampling(mode, signature.backend),
            **cls.model_recommendations(signature, mode),
        }

    @classmethod
    def resolve_sampling_defaults(
        cls, signature: ModelSignature, thinking: bool,
        recommendations: Mapping[str, object],
        recommendation_sources: Mapping[str, str], *,
        vocabulary_size: int | None = None, inherit: bool = True,
    ) -> tuple[dict, dict, list[str]]:
        """Resolve native and profile defaults before explicit overrides.

        Parameters
        ----------
        signature: ModelSignature
            Reliable loaded or cached model identity and format evidence.
        thinking: bool
            Requested thinking mode.
        recommendations: Mapping[str, object]
            Validated native recommendations from the selected revision.
        recommendation_sources: Mapping[str, str]
            Provenance labels of the native recommendations.
        vocabulary_size: int | None, optional
            Known vocabulary bound used to validate profile values. Defaults
            to None.
        inherit: bool, optional
            Whether to use the model's profiles. False gives the independent
            policy of side calls. Defaults to True.

        Returns
        -------
        tuple[dict, dict, list[str]]
            Resolved defaults, their provenance, and diagnostics.

        """

        backend = signature.backend
        native = defaults(backend)
        sources = {key: "backend_default" for key in native}
        native.update(DETECTION_DEFAULTS if inherit else
                      dict.fromkeys(DETECTION_DEFAULTS, False))
        sources.update(dict.fromkeys(
            DETECTION_DEFAULTS, "class_default" if inherit else
            "independent_policy",
        ))
        diagnostics = []
        if inherit or backend == "torch":
            native.update(recommendations)
            sources.update(recommendation_sources)
        if inherit and cls.capability(signature) != "unknown":
            mode = cls.sampling_mode(signature, thinking)
            for label, profile in (
                ("family_profile", cls.recommended_sampling(mode, backend)),
                ("model_profile", cls.model_recommendations(signature, mode)),
            ):
                for name, value in profile.items():
                    try:
                        native.update(normalize(
                            {name: value}, backend,
                            vocabulary_size=vocabulary_size,
                        ))
                    except ValueError as error:
                        diagnostics.append(f"Ignored {label}: {error}")
                    else:
                        sources[name] = label
        return native, sources, diagnostics

    @classmethod
    def parameter_schema(
        cls, backend: str | None = None,
    ) -> tuple[GenerationParameter, ...]:
        """Describe core or backend-specific settings without loading weights.

        Parameters
        ----------
        backend: str | None, optional
            Explicit mlx or torch backend. None describes common core settings.

        Returns
        -------
        tuple[GenerationParameter, ...]
            Immutable semantic definitions with class defaults.

        Raises
        ------
        ValueError
            If the backend is another one.

        """

        common = (
            GenerationParameter(
                "thinking", "boolean", False,
                "Request thinking through the compatible chat template.",
            ),
            GenerationParameter(
                "temperature", "number", 0.0,
                "Finite nonnegative native temperature; zero disables "
                "sampling through the existing backend policy.",
                minimum=0, group="Sampling",
            ),
            GenerationParameter(
                "max_new_tokens", "integer", None,
                "Positive output limit, or None for remaining-context Auto.",
                minimum=1, nullable=True,
            ),
            GenerationParameter(
                "block_unrequested_cjk", "boolean", True,
                "Best-effort suppression of CJK script not requested in "
                "the original user-authored language context.",
            ),
        )
        if backend is None:
            return common
        if backend not in ("mlx", "torch"):
            raise ValueError("Select mlx or torch for the native schema.")
        return common + tuple(
            GenerationParameter(**definition)
            for definition in definitions(backend)
        )

    def repetition_markers(self) -> tuple[int, int] | None:
        """Return verified thinking marker IDs for this implementation.

        Returns
        -------
        tuple[int, int] | None
            Opening and closing IDs, or None if they are unknown. Subclasses
            may specialize the phase protocol when it is supported by
            completion handling.

        """

        return thinking_markers(self._runtime.tokenizer)

    @property
    def native_recommendation_sources(self) -> dict[str, str]:
        """Return where the native recommendations come from.

        Returns
        -------
        dict[str, str]
            For each recommended value ``model_native``, the model's own
            file, or ``loaded_native``, only seen in the loaded model.

        """

        return dict(self._runtime.native_sampling_sources)

    @property
    def sampling_diagnostics(self) -> tuple[str, ...]:
        """Return diagnostics from model-native sampling inspection.

        Returns
        -------
        tuple[str, ...]
            Immutable descriptions of ignored or unavailable recommendations.

        """

        return self._runtime.sampling_diagnostics

    def validate_generation(self, settings: GenerationSettings) -> None:
        """Validate a snapshot against the actual backend and model.

        Parameters
        ----------
        settings: GenerationSettings
            Validated generic settings with sparse native sampling overrides.

        Raises
        ------
        ValueError
            If an explicit override is unsupported or invalid for this model.

        """

        normalize(
            dict(settings.sampling), self.backend,
            vocabulary_size=self._runtime.vocabulary_size,
        )

    def template_arguments(
        self, settings: GenerationSettings,
    ) -> dict[str, object]:
        """Translate the request into controls for the selected template.

        Parameters
        ----------
        settings: GenerationSettings
            Current call's immutable settings snapshot.

        Returns
        -------
        dict[str, object]
            Template controls, excluding tokenize/return-dict transport flags.

        Notes
        -----
        Format-specific classes may override this method. The returned values
        are captured once per call, so template rendering and tokenization use
        the same arguments. Unsupported switches must not be reported as a
        proven model capability.

        """

        return {
            "add_generation_prompt": True,
            "enable_thinking": settings.thinking,
        }

    def _checked_template_arguments(
        self,
        settings: GenerationSettings,
    ) -> dict[str, object]:
        """Validate template controls for generation and optional preflight.

        Parameters
        ----------
        settings: GenerationSettings
            The immutable settings for the intended invocation.

        Returns
        -------
        dict[str, object]
            Independent template arguments excluding transport flags.

        """

        arguments = self.template_arguments(settings)
        if not isinstance(arguments, Mapping):
            raise ValueError("Template arguments must be a mapping.")
        if arguments.keys() & {"tokenize", "return_dict"}:
            raise ValueError("Template transport flags are managed by LLM.")
        return deepcopy(dict(arguments))

    def _preflight_compact_context(
        self,
        baseline: Sequence[Mapping[str, str]],
        candidate: Sequence[Mapping[str, str]],
        settings: GenerationSettings,
        max_tokens: int,
    ) -> _CompactContextPreflight:
        """Check optional prompt growth against actual template and window.

        Parameters
        ----------
        baseline: Sequence[Mapping[str, str]]
            Complete messages without the compact section.
        candidate: Sequence[Mapping[str, str]]
            Complete messages including optional context and provenance.
        settings: GenerationSettings
            Intended call settings, including the effective thinking flag.
        max_tokens: int
            Maximum additional formatted input tokens.

        Returns
        -------
        _CompactContextPreflight
            Actual counts and admission reason. Failure discards only the
            optional context; ordinary generation keeps its own validation.

        Notes
        -----
        Auto reserves all remaining baseline context for output, so nothing
        that makes the prompt longer is admitted then. This method neither
        loads a model nor calls generation, even when preflight fails.

        """

        base_count = candidate_count = None
        if not self._generation_lock.acquire(blocking=False):
            return _CompactContextPreflight("preflight_unavailable")
        try:
            if self.closed:
                return _CompactContextPreflight("preflight_unavailable")
            arguments = self._checked_template_arguments(settings)
            tokenizer = self._runtime.tokenizer
            base_count = len(
                tokenizer.apply_chat_template(
                    _checked_messages(baseline),
                    tokenize=True,
                    return_dict=False,
                    **deepcopy(arguments),
                )
            )
            candidate_count = len(
                tokenizer.apply_chat_template(
                    _checked_messages(candidate),
                    tokenize=True,
                    return_dict=False,
                    **deepcopy(arguments),
                )
            )
            if min(base_count, candidate_count) < 1:
                reason = "preflight_unavailable"
            elif candidate_count - base_count > max_tokens:
                reason = "actual_budget_exceeded"
            else:
                remaining = self._runtime.remaining_context(base_count)
                reserve = settings.max_new_tokens
                if reserve is None:
                    reserve = remaining
                if remaining < reserve:
                    reason = "baseline_output_no_room"
                elif (
                    settings.max_new_tokens is None
                    and candidate_count > base_count
                ):
                    reason = "auto_output_allowance"
                elif remaining - (candidate_count - base_count) < reserve:
                    reason = "context_no_room"
                else:
                    reason = "accepted"
        except GenerationCancelled:
            raise
        except Exception:
            # Optional preflight is advisory, never an alternative to the
            # authoritative validation and error handling of generation.
            reason = "preflight_unavailable"
        finally:
            self._generation_lock.release()
        return _CompactContextPreflight(reason, base_count, candidate_count)

    def configure_generation(
        self,
        settings: Mapping[str, object],
        *,
        trace: TraceSink | None = None,
        trace_turn_id: str | None = None,
    ) -> None:
        """Replace validated defaults for subsequent calls only.

        Parameters
        ----------
        settings: Mapping[str, object]
            Sparse supported overrides.
        trace: TraceSink | None, optional
            Sink for this configuration change. Defaults to a null sink.
        trace_turn_id: str | None, optional
            Optional conversation-turn correlation identifier.

        Raises
        ------
        ValueError
            If a setting is unknown, or invalid for this model.

        Notes
        -----
        Validation completes before assignment. A running call keeps its old
        immutable snapshot. A trace failure after assignment does not roll
        the configured values back.

        """

        before = self._settings
        updated = before.updated(settings)
        self.validate_generation(updated)
        self._settings = updated
        sink = trace if trace is not None else NullTraceLogger()
        sink.settings_changed(
            "generation.settings.changed", component="llm",
            before=before.to_dict(), after=self._settings.to_dict(),
            turn_id=trace_turn_id,
        )
        # Presence matters even when an explicit value equals its default.
        added = set(dict(updated.sampling)) - set(dict(before.sampling))
        if added:
            sink.emit(
                "generation.settings.overrides.changed", component="llm",
                data={"added": sorted(added), "settings": updated.to_dict()},
                turn_id=trace_turn_id,
            )

    def generate(
        self,
        messages: Sequence[Mapping[str, str]],
        *,
        settings: Mapping[str, object] | GenerationSettings | None = None,
        inherit_sampling: bool = True,
        _settings_sources: Mapping[str, str] | None = None,
        _project_context: Mapping[str, object] | None = None,
        _side_call: bool = False,
        trace: TraceSink | None = None,
        trace_turn_id: str | None = None,
        token_callback: Callable[[str], None] | None = None,
        stop_requested: Callable[[], bool] | None = None,
        language_context: Sequence[str] | None = None,
        usage_callback: Callable[[int, int], None] | None = None,
        result_callback: Callable[[GenerationResult], None] | None = None,
    ) -> GenerationResult:
        """Generate from explicit messages without retaining a conversation.

        Parameters
        ----------
        messages: Sequence[Mapping[str, str]]
            Nonempty role/content messages. Content is copied verbatim; system
            messages are allowed only first. No history is added implicitly.
        settings: Mapping[str, object] | GenerationSettings | None, optional
            Sparse overrides or a complete immutable snapshot. Omission uses
            instance defaults; an explicit max_new_tokens=None requests Auto.
        inherit_sampling: bool, optional
            Inherit instance sampling overrides and imported MLX defaults.
            False retains independent native defaults for bounded side calls.
            Explicit call overrides remain possible. Defaults to True.
        _settings_sources: Mapping[str, str] | None, optional
            Internal provenance for a complete conversation snapshot.
        _project_context: Mapping[str, object] | None, optional
            Standard temperature and saved override provenance for a project.
        _side_call: bool, optional
            Internal mark of a conversation's side call, such as a tool's own
            request. Answer repetition detection is then off by default;
            an explicit instance, project or call value still applies.
        trace: TraceSink | None, optional
            Trace sink for this call only. Defaults to a null sink.
        trace_turn_id: str | None, optional
            Correlating conversation-turn identifier.
        token_callback: Callable[[str], None] | None, optional
            MLX text fragments or the complete Torch output. Errors propagate.
        stop_requested: Callable[[], bool] | None, optional
            Current call's cancellation predicate. No previous predicate is
            reused. Cancellation propagates as GenerationCancelled.
        language_context: Sequence[str] | None, optional
            Original user-authored messages for the language safeguard. None
            uses user-role messages; an empty sequence grants no permission.
        usage_callback: Callable[[int, int], None] | None, optional
            Consumer of prompt/output token deltas, including live MLX output.
        result_callback: Callable[[GenerationResult], None] | None, optional
            Called after a nonempty result is prepared and before final output
            tracing. Conversation owners commit the reply in it. Errors
            propagate.

        Returns
        -------
        GenerationResult
            Immutable output, settings, usage, and completion observations.

        Raises
        ------
        RuntimeError
            If closed, another call is active, or backend generation fails.
        ValueError
            If messages/settings/callbacks are invalid or Auto cannot resolve
            a usable remaining context.
        IncompleteModelResponse
            If the backend produces no usable text.
        GenerationCancelled
            If ``stop_requested`` asks for it.

        """

        if not self._generation_lock.acquire(blocking=False):
            raise RuntimeError("This LLM is already generating a response.")
        try:
            return self._generate(
                messages, settings=settings, trace=trace,
                inherit_sampling=inherit_sampling,
                _settings_sources=_settings_sources,
                _project_context=_project_context, _side_call=_side_call,
                trace_turn_id=trace_turn_id, token_callback=token_callback,
                stop_requested=stop_requested,
                language_context=language_context,
                usage_callback=usage_callback, result_callback=result_callback,
            )
        finally:
            self._generation_lock.release()

    def _generate(
        self, messages: Sequence[Mapping[str, str]], **options: object,
    ) -> GenerationResult:
        """Resolve and execute a call while the runtime guard is held.

        Parameters
        ----------
        messages: Sequence[Mapping[str, str]]
            Explicit messages from the caller.
        **options: object
            Named execution services and settings accepted by ``generate``.

        Returns
        -------
        GenerationResult
            The completed backend observation, without retained history.

        """

        if self.closed:
            raise RuntimeError("This LLM is closed. Create a new instance.")
        started = perf_counter()
        supplied = options["settings"]
        inherit = options["inherit_sampling"]
        _check_bool(inherit, "inherit_sampling")
        if isinstance(supplied, GenerationSettings):
            requested = supplied
            provenance = options["_settings_sources"]
            origins = {key: "call" for key in requested.to_dict()}
            if provenance is not None:
                if not isinstance(provenance, Mapping):
                    raise ValueError("Settings provenance must be a mapping.")
                if provenance.keys() != origins.keys():
                    raise ValueError(
                        "Settings provenance does not match values."
                    )
                origins.update(provenance)
        else:
            overrides = {} if supplied is None else supplied
            base = self._settings if inherit else replace(
                self._settings, sampling=()
            )
            requested = base.updated(overrides)
            origins = {
                key: "call" if key in overrides else "instance"
                for key in requested.to_dict()
            }
        self.validate_generation(requested)
        # Independent calls retain native policies without model profiles:
        # Torch imports native recommendations, MLX uses backend defaults.
        project_context = options["_project_context"] or {}
        native, sources, diagnostics = self.resolve_sampling_defaults(
            self.signature, requested.thinking,
            self._runtime.native_sampling,
            self._runtime.native_sampling_sources,
            vocabulary_size=self._runtime.vocabulary_size,
            inherit=inherit,
        )
        diagnostics = (list(self.sampling_diagnostics)
                       + list(project_context.get("diagnostics", ()))
                       + diagnostics)
        if inherit and options["_side_call"]:
            # A tool checks its own replies, and it may ask for repetitive
            # ones, such as notes or table rows. Explicit values follow.
            native["detect_repetition_answer"] = False
            sources["detect_repetition_answer"] = "side_call_policy"
        native.update(dict(requested.sampling))
        sources.update(origins)
        checked = _checked_messages(messages)
        for name in (
            "token_callback", "stop_requested", "usage_callback",
            "result_callback",
        ):
            value = options[name]
            if value is not None and not callable(value):
                raise ValueError(f"{name} must be callable or None.")
        language_context = options["language_context"]
        if language_context is None:
            language_context = [
                item["content"] for item in checked if item["role"] == "user"
            ]
        elif (
            isinstance(language_context, (str, bytes))
            or not isinstance(language_context, Sequence)
            or not all(isinstance(item, str) for item in language_context)
        ):
            raise ValueError("language_context must be a sequence of text.")
        trace = options["trace"]
        sink = trace if trace is not None else NullTraceLogger()
        trace_turn_id = options["trace_turn_id"]
        arguments = self._checked_template_arguments(requested)
        frozen_arguments = _freeze_mapping(arguments)
        tokenizer = self._runtime.tokenizer
        detect_thinking = native["detect_repetition_thinking"]
        detect_answer = native["detect_repetition_answer"]
        markers = (self.repetition_markers()
                   if detect_thinking or detect_answer else None)
        tokens = tokenizer.apply_chat_template(
            checked, tokenize=True, return_dict=False, **arguments
        )
        try:
            rendered_prompt = tokenizer.apply_chat_template(
                checked, tokenize=False, **arguments
            )
        except (TypeError, ValueError):
            rendered_prompt = None
        # None if this tokenizer cannot give the prompt as text.
        opens_thinking = (
            rendered_prompt.rstrip().endswith("<think>")
            if isinstance(rendered_prompt, str) else None
        )
        token_budget = requested.max_new_tokens
        if token_budget is None:
            token_budget = self._runtime.remaining_context(len(tokens))
        resolved = replace(
            requested, max_new_tokens=token_budget, sampling=native,
        )
        block_cjk = (
            requested.block_unrequested_cjk
            and not _allows_cjk(language_context)
        )
        blocked = self._runtime.blocked_token_ids(block_cjk)
        monitor = None
        if detect_thinking or detect_answer:
            monitor = RepetitionMonitor(
                self.repetition_policy, markers, opens_thinking,
                detect_thinking, detect_answer,
            )
            if markers is None and not detect_answer:
                monitor.disable("Thinking delimiters are not reliable IDs.")
        call_id = sink.new_id("llm-call")
        call = CallState(
            sink, trace_turn_id, options["token_callback"],
            options["stop_requested"], options["usage_callback"], blocked,
            monitor, call_id=call_id,
        )
        generation = {
            "temperature": resolved.temperature,
            "max_new_tokens": token_budget,
            "sampling": resolved.temperature > 0,
            "cjk_blocking_requested": block_cjk,
            "cjk_tokens_blocked": bool(blocked),
            "cjk_suppressed_token_count": len(blocked),
            **active_sampling(native, self.backend, resolved.temperature),
        }
        if monitor is not None and monitor.unavailable is None:
            generation["detect_repetition_thinking"] = bool(
                detect_thinking and markers is not None
            )
            generation["detect_repetition_answer"] = detect_answer
        descriptor = self.descriptor
        current_user = int(checked[-1]["role"] == "user")
        input_data: dict[str, object] = {
            "call_id": call_id,
            "call_count_for_question": 1,
            "model_id": self.model_id, "model_source": self.model_source,
            "requested_revision": descriptor.signature.requested_revision,
            "resolved_revision": descriptor.signature.resolved_revision,
            "backend": self.backend, "device": self.device,
            "history_message_count": len(checked) - current_user,
            "current_user_message_count": current_user,
            "message_count": len(checked),
            "roles": [item["role"] for item in checked],
            "input_token_count": len(tokens),
            "prompt_token_count": len(tokens),
            "thinking": requested.thinking,
            "generation": generation, "chat_template": dict(arguments),
            "requested_generation": requested.to_dict(),
            "resolved_generation": resolved.to_dict(),
            "generation_provenance": {
                "implementation": descriptor.implementation,
                "selection_reason": descriptor.selection_reason,
                "thinking_capability": descriptor.thinking_capability,
                "sources": dict(sources),
                "inherit_sampling": inherit,
                "sampling_diagnostics": list(diagnostics),
                **project_context,
            },
        }
        artifact_stem = call_id
        if sink.include_content:
            input_data["messages_artifact"] = sink.artifact(
                f"{artifact_stem}-messages", checked
            )
            if rendered_prompt is not None:
                input_data["rendered_prompt_artifact"] = sink.artifact(
                    f"{artifact_stem}-rendered-prompt",
                    rendered_prompt, text=True,
                )
        if sink.include_token_ids:
            input_data["input_token_ids_artifact"] = sink.artifact(
                f"{artifact_stem}-input-token-ids", list(tokens)
            )
        sink.emit(
            TRACE_EVENT_LLM_CALL_INPUT, component="chat", data=input_data,
            turn_id=trace_turn_id,
        )
        output = None
        result = None
        error = None
        generation_started = None
        generation_span_id = None
        duration = None
        try:
            call.count(len(tokens), 0)
            generation_started = perf_counter()
            with sink.span(
                "llm.call", component="chat",
                data={
                    "backend": self.backend, "model_id": self.model_id,
                    "prompt_token_count": len(tokens),
                    "max_new_tokens": token_budget,
                    "temperature": resolved.temperature,
                    "call_id": call_id,
                },
                turn_id=trace_turn_id,
            ) as generation_span_id:
                output = self._runtime.generate(tokens, resolved, call)
            duration = (perf_counter() - generation_started) * 1000
            answer = output.text
            if (not isinstance(answer, str) or (not answer.strip() and
                    output.finish_reason != "repetition")):
                raise IncompleteModelResponse(
                    _TEXTS.NO_TEXT, reason="empty_answer",
                    finish_reason=output.finish_reason,
                    raw_text=answer if isinstance(answer, str) else "",
                )
            prompt_opens = (
                opens_thinking is True
                and "<think>" not in answer and "</think>" not in answer
            )
            count, count_source = (
                output.output_token_count, output.output_token_count_source
            )
            if sink.enabled and count is None:
                count = _text_token_count(tokenizer, answer)
                count_source = (
                    "retokenized_decoded_text" if count is not None
                    else "unavailable"
                )
            text = answer.strip()
            repetition = monitor.report() if monitor is not None else {}
            result = GenerationResult(
                text=text, raw_text=answer, finish_reason=output.finish_reason,
                thinking_observed=(prompt_opens or bool(extract_thinking(text))
                                   or (repetition.get("detected", False) and
                                       repetition.get("phase") == "thinking")),
                prompt_opens_thinking=prompt_opens,
                input_token_count=len(tokens), output_token_count=count,
                output_token_count_source=count_source,
                requested_settings=requested, resolved_settings=resolved,
                settings_sources=tuple(sources.items()),
                call_id=call_id,
                generation_duration_ms=duration,
                applied_settings=tuple(generation.items()),
                template_arguments=frozen_arguments,
                model_signature=descriptor.signature,
                implementation=descriptor.implementation,
                selection_reason=descriptor.selection_reason,
                sampling_diagnostics=tuple(diagnostics),
                project_configuration=_freeze_mapping(project_context),
                repetition=_freeze_mapping(repetition),
            )
            if options["result_callback"] is not None:
                options["result_callback"](result)
        except BaseException as caught:
            error = caught
            raise
        finally:
            # The native result and its terminal outcome are independent of
            # acceptance by the caller. Preserve available evidence even if
            # the adapter, validation, or result callback raises.
            if duration is None and generation_started is not None:
                duration = (perf_counter() - generation_started) * 1000
            observed = (output if output is not None
                        else call.observation.result)
            self._record_output(
                call, observed, result, error, len(tokens), started,
                duration, generation_span_id,
            )
        return result

    def _record_output(
        self, call: CallState, observed: BackendResult | None,
        result: GenerationResult | None, error: BaseException | None,
        input_count: int, started: float, duration: float | None,
        generation_span_id: str | None,
    ) -> None:
        """Persist one terminal call observation, including rejected output.

        Parameters
        ----------
        call: CallState
            Call identity, trace sink and retained backend diagnostics.
        observed: BackendResult | None
            Returned native result or the latest partial observation.
        result: GenerationResult | None
            Prepared LLM result, if validation reached that boundary.
        error: BaseException | None
            Error to propagate; None when a result is returned.
        input_count: int
            Number of formatted input tokens.
        started: float
            Reply start time on the monotonic clock.
        duration: float | None
            Native generation duration in milliseconds, when attempted.
        generation_span_id: str | None
            Correlation to the native generation span, when started.

        Notes
        -----
        A returned result is not proof of application-level completion.
        RAG and tools retain their own completion and acceptance policies.
        The success callback remains before final trace emission so a trace
        storage failure does not roll back an already committed reply.

        """

        sink = call.trace
        if not sink.enabled:
            return
        if isinstance(error, GenerationCancelled):
            outcome = "cancelled"
        elif isinstance(error, IncompleteModelResponse):
            outcome = "incomplete"
        elif error is not None:
            outcome = "failed"
        else:
            outcome = "returned"
        answer = observed.text if observed is not None else None
        counted = result if result is not None else observed
        count = getattr(counted, "output_token_count", None)
        source = getattr(counted, "output_token_count_source", None)
        complete = call.observation.count_complete
        if complete is None and source in (
            "generated_tokens", "generated_token_ids",
        ) and count is not None:
            complete = True
        repetition = (call.repetition.report()
                      if call.repetition is not None else {})
        data: dict[str, object] = {
            "call_id": call.call_id, "call_count_for_question": 1,
            "generation_span_id": generation_span_id,
            "model_id": self.model_id, "input_token_count": input_count,
            "outcome": outcome,
            "output_token_count": count,
            "output_token_count_source": source,
            "output_token_count_complete": complete,
            "finish_reason": (observed.finish_reason
                              if observed is not None else None),
            "thinking_observed": (result.thinking_observed
                                  if result is not None else None),
            "repetition": repetition,
            "generation_duration_ms": (round(duration, 3)
                                       if duration is not None else None),
            "reply_duration_ms": round((perf_counter() - started) * 1000, 3),
        }
        if call.observation.errors:
            data["observation_errors"] = dict(call.observation.errors)
        if error is not None:
            data["error_type"] = type(error).__name__
            data["message"] = str(error)
            if isinstance(error, GenerationCancelled):
                data["reason"] = "user_stop"
            elif isinstance(error, IncompleteModelResponse):
                data["reason"] = error.reason
        if isinstance(answer, str):
            text = answer.strip()
            data["character_count"] = len(text)
            data["raw_character_count"] = len(answer)
            if sink.include_content:
                data["raw_text_artifact"] = sink.artifact(
                    f"{call.call_id}-raw-text", answer, text=True,
                )
                data["answer_artifact"] = sink.artifact(
                    f"{call.call_id}-answer", text, text=True,
                )
        sink.emit(
            TRACE_EVENT_LLM_CALL_OUTPUT, component="chat", data=data,
            turn_id=call.trace_turn_id, duration_ms=duration,
            status="completed" if outcome == "returned" else outcome,
        )

    def count_text_tokens(self, text: str) -> int | None:
        """Retokenize decoded text without invoking model inference.

        Parameters
        ----------
        text: str
            Text to encode with this model's loaded tokenizer.

        Returns
        -------
        int | None
            Count of re-encoded tokens, or None when unavailable. This is
            not an observation of the original generated token IDs.

        Raises
        ------
        RuntimeError
            If this LLM is closed.
        ValueError
            If the value is not text.

        """

        if self.closed:
            raise RuntimeError("This LLM is closed.")
        if not isinstance(text, str):
            raise ValueError("Expected text to tokenize.")
        return _text_token_count(self._runtime.tokenizer, text)

    def close(self) -> None:
        """Close owned resources once when no generation is active.

        Raises
        ------
        RuntimeError
            If a call is currently using this LLM.

        """

        if not self._generation_lock.acquire(blocking=False):
            raise RuntimeError("Cannot close an LLM while it is generating.")
        try:
            if (
                self._runtime.model is None
                and self._runtime.tokenizer is None
            ):
                return
            self._runtime.close()
        finally:
            self._generation_lock.release()


class GenericLLM(LLM):
    """Use the selected tokenizer template without family-specific behavior.

    The factory chooses this implementation when reliable specialized evidence
    is absent or ambiguous. Loading and unsupported-configuration errors still
    propagate. See ``LLM`` for constructor parameters and the generation API.

    """


def _checked_messages(
    messages: Sequence[Mapping[str, str]],
) -> list[dict[str, str]]:
    """Copy validated role/content messages without modifying their text.

    Parameters
    ----------
    messages: Sequence[Mapping[str, str]]
        Explicit caller-supplied message sequence.

    Returns
    -------
    list[dict[str, str]]
        Independent message mappings containing role and content only.

    Raises
    ------
    ValueError
        If the sequence, roles, system placement, or content is invalid.

    """

    if (
        isinstance(messages, (str, bytes))
        or not isinstance(messages, Sequence) or not messages
    ):
        raise ValueError("LLM messages must be a nonempty sequence.")
    checked = []
    for index, message in enumerate(messages):
        if not isinstance(message, Mapping):
            raise ValueError("Every LLM message must be a mapping.")
        role, content = message.get("role"), message.get("content")
        if role not in ("system", "user", "assistant"):
            raise ValueError("An LLM message has an invalid role.")
        if role == "system" and index != 0:
            raise ValueError("A system message can only appear first.")
        if not isinstance(content, str) or not content.strip():
            raise ValueError("An LLM message has empty content.")
        checked.append({"role": role, "content": content})
    return checked
