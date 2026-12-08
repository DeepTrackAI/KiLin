"""Execute model loading and generation through optional local backends.

Each runtime owns reusable model/tokenizer resources. A separate call record
carries cancellation, callbacks, traces, and language suppression; none of
those execution choices is stored on a shared runtime. Backend dependencies
are imported only when their loader or generation operation is invoked.

Key Features
------------
- Load one local or Hugging Face model through the selected backend.
- Preserve existing MLX streaming and Torch generation policies.
- Keep callbacks, cancellation, language decisions, and usage local to a call.
- Release owned resources after closing or a failed loading operation.

Module Structure
----------------
``BackendRuntime`` stores reusable resources and context metadata.
``MLXBackend`` and ``TorchBackend`` implement inference. ``CallState`` carries
execution services and private failure observations, while ``BackendResult``
returns available native output.
``load_backend`` resolves the model source and loads its resources once.

Examples
--------
Constructing an empty adapter does not import Torch or load any model:

>>> from kilin.llm._backends import TorchBackend
>>> runtime = TorchBackend("example/model")
>>> runtime.closed
True

"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
import gc
import json
from importlib import import_module
from pathlib import Path
import re

from kilin._model_completion import GenerationCancelled
from kilin.huggingface import cached_model_snapshot
from kilin.runtime import BACKEND_MLX, torch_device
from kilin.trace_logging import (
    TRACE_EVENT_LLM_CALL_OUTPUT_TOKENS,
    NullTraceLogger,
    TraceSink,
)

from ._helpers import (
    _check_bool,
    _cjk_token_ids,
    _config_value,
    _configured_context_size,
    _mlx_token_blocker,
)
from ._repetition import RepetitionMonitor
from ._rng import mlx_sampler, torch_rng
from ._sampling import (
    FILTERS, NATIVE_SAMPLING_KEYS, active_sampling, defaults, model_defaults,
)
from ._types import GenerationSettings, ModelSignature

__all__ = []


@dataclass(frozen=True, slots=True)
class BackendResult:
    """Return backend observations without retaining mutable last-call fields.

    Parameters
    ----------
    text: str | None
        Decoded generated text; None when decoding was not available.
    finish_reason: str | None, optional
        Native termination reason when supplied by the backend.
    output_token_count: int | None, optional
        Actual generated-token count when available.
    output_token_count_source: str | None, optional
        Description of the counting mechanism.

    """

    text: str | None
    finish_reason: str | None = None
    output_token_count: int | None = None
    output_token_count_source: str | None = None


@dataclass(slots=True)
class _CallObservation:
    """Retain available native output even when the adapter raises.

    Attributes
    ----------
    result: BackendResult | None
        Latest available decoded text, termination and usage observation.
    count_complete: bool | None
        Whether the count covers the returned or yielded native sequence.
        False for a partial snapshot; None when no count is known.
    errors: dict[str, dict[str, str]]
        Errors encountered while retaining diagnostics after a native failure
        or cancellation. They must not replace the primary outcome.

    """

    result: BackendResult | None = None
    count_complete: bool | None = None
    errors: dict[str, dict[str, str]] = field(default_factory=dict)

    def note_error(self, stage: str, error: BaseException) -> None:
        """Retain a secondary diagnostic failure without replacing Stop.

        Parameters
        ----------
        stage: str
            Diagnostic operation that could not be completed.
        error: BaseException
            Error from that diagnostic operation.

        """

        self.errors[stage] = {
            "error_type": type(error).__name__, "message": str(error),
        }


@dataclass(frozen=True, slots=True)
class CallState:
    """Carry execution services and language policy for one generation.

    Parameters
    ----------
    trace: TraceSink
        Caller-owned sink for this call only.
    trace_turn_id: str | None, optional
        Correlating conversation-turn identifier.
    token_callback: Callable[[str], None] | None, optional
        Consumer of decoded output fragments.
    stop_requested: Callable[[], bool] | None, optional
        Current call's Stop predicate.
    usage_callback: Callable[[int, int], None] | None, optional
        Consumer of input/output token deltas, including live MLX output.
    blocked_token_ids: tuple[int, ...], optional
        Cached vocabulary IDs selected for suppression on this call.
    repetition: RepetitionMonitor | None, optional
        Call-local phase tracker and detector owned by the LLM.
    call_id: str | None, optional
        Identity of the LLM call, independent of the conversation turn.
    observation: _CallObservation, optional
        Private mutable evidence for this attempt, never stored on a runtime.

    """

    trace: TraceSink
    trace_turn_id: str | None = None
    token_callback: Callable[[str], None] | None = None
    stop_requested: Callable[[], bool] | None = None
    usage_callback: Callable[[int, int], None] | None = None
    blocked_token_ids: tuple[int, ...] = ()
    repetition: RepetitionMonitor | None = None
    call_id: str | None = None
    observation: _CallObservation = field(default_factory=_CallObservation)

    def record_tokens(
        self, input_count: int, ids: list[int | None] | None,
    ) -> None:
        """Record the available token sequence without guessing missing IDs.

        Parameters
        ----------
        input_count: int
            Number of prompt tokens.
        ids: list[int | None] | None
            Observed output IDs in order, with None for unavailable IDs.
            None means the sequence was not collected.

        Notes
        -----
        Completeness of IDs is relative to the observed count, not proof
        that a failed backend exposed every token it generated.

        """

        result = self.observation.result
        if (not self.trace.enabled or result is None
                or result.output_token_count is None):
            return
        count = result.output_token_count
        data: dict[str, object] = {
            "input_token_count": input_count,
            "output_token_count": count,
            "generated_token_count": count,
            "output_token_count_source": result.output_token_count_source,
            "output_token_count_complete": self.observation.count_complete,
        }
        if self.call_id is not None:
            data["call_id"] = self.call_id
        if self.trace.include_token_ids and ids is not None:
            stem = (self.call_id or self.trace_turn_id
                    or self.trace.new_id("chat-output"))
            observed = sum(type(token) is int for token in ids)
            data["output_token_ids_observed_count"] = observed
            data["output_token_ids_complete"] = observed == count
            data["output_token_ids_artifact"] = self.trace.artifact(
                f"{stem}-output-token-ids", ids
            )
        self.trace.emit(
            TRACE_EVENT_LLM_CALL_OUTPUT_TOKENS,
            component="chat", data=data, turn_id=self.trace_turn_id,
        )

    def stopped(self) -> bool:
        """Return whether this call's caller has requested cancellation.

        Returns
        -------
        bool
            True when the supplied predicate reports Stop.

        """

        return (
            self.stop_requested is not None
            and bool(self.stop_requested())
        )

    def count(self, input_tokens: int, output_tokens: int) -> None:
        """Report token deltas without adding runtime-global counters.

        Parameters
        ----------
        input_tokens: int
            Number of newly consumed prompt tokens.
        output_tokens: int
            Number of newly generated output tokens.

        """

        if self.usage_callback is not None:
            self.usage_callback(input_tokens, output_tokens)


class BackendRuntime:
    """Own reusable resources shared by sequential generation calls.

    Parameters
    ----------
    model_id: str
        Requested model identifier or local path.
    backend: str
        Selected backend name.

    Notes
    -----
    Construction is model-free. ``load_backend`` performs real loading. The
    concrete subclasses supply backend execution without conversation state.

    """

    def __init__(self, model_id: str, backend: str) -> None:
        """Initialize an empty reusable runtime.

        Parameters
        ----------
        model_id: str
            Requested model identifier or path.
        backend: str
            Selected execution backend.

        """

        self.model_id = model_id
        self.backend = backend
        self.model = None
        self.tokenizer = None
        self.mlx_config = None
        self.device = ""
        self.model_source = model_id
        self.requested_revision: str | None = None
        self.resolved_revision: str | None = None
        self._cjk_token_ids: tuple[int, ...] | None = None
        self.native_sampling: dict[str, object] = {}
        self.native_sampling_sources: dict[str, str] = {}
        self.sampling_diagnostics: tuple[str, ...] = ()

    @property
    def closed(self) -> bool:
        """Return whether model/tokenizer resources are unavailable.

        Returns
        -------
        bool
            True before loading and after resources are closed.

        """

        return self.model is None or self.tokenizer is None

    @property
    def signature(self) -> ModelSignature:
        """Describe metadata from the runtime actually selected by the loader.

        Returns
        -------
        ModelSignature
            Immutable available evidence; missing fields remain unknown.

        """

        config = self.mlx_config if self.backend == BACKEND_MLX else None
        if config is None:
            config = getattr(
                self.model,
                "args" if self.backend == BACKEND_MLX else "config",
                None,
            )
        model_type = _config_value(config, "model_type")
        architectures = _config_value(config, "architectures")
        template = getattr(self.tokenizer, "chat_template", None)
        return ModelSignature(
            model_id=self.model_id,
            backend=self.backend,
            model_type=model_type if isinstance(model_type, str) else None,
            architectures=tuple(
                value for value in architectures if isinstance(value, str)
            ) if isinstance(architectures, (list, tuple)) else (),
            chat_template=template if isinstance(template, str) else None,
            requested_revision=self.requested_revision,
            resolved_revision=self.resolved_revision,
        )

    @property
    def vocabulary_size(self) -> int | None:
        """Return an explicit model vocabulary bound when available.

        Returns
        -------
        int | None
            Known model vocabulary size, not tokenizer length; unknown is None.

        """

        config = self.mlx_config if self.backend == "mlx" else getattr(
            self.model, "config", None
        )
        for candidate in (
            getattr(self.model, "args", None),
            _config_value(config, "text_config"), config,
        ):
            size = _config_value(candidate, "vocab_size")
            if type(size) is int and size > 0:
                return size
        return None

    def remaining_context(self, prompt_tokens: int) -> int:
        """Resolve Auto using the loaded model's explicit context metadata.

        Parameters
        ----------
        prompt_tokens: int
            Number of formatted prompt tokens.

        Returns
        -------
        int
            Positive generation allowance remaining in the model context.

        Raises
        ------
        ValueError
            If context metadata is unavailable or the prompt fills it.

        Notes
        -----
        Explicit numeric generation limits do not call this method and are
        not clamped. Tokenizer limits and attention windows are not context
        metadata substitutes.

        """

        if self.backend == BACKEND_MLX:
            context = _configured_context_size(self.mlx_config)
            if context is None:
                context = _configured_context_size(
                    getattr(self.model, "args", None)
                )
        else:
            context = _configured_context_size(
                getattr(self.model, "config", None)
            )
        if context is None:
            raise ValueError(
                "This model does not report a usable context size. Set an "
                "explicit maximum output-token limit (max_new_tokens) "
                "instead of Auto."
            )
        remaining = context - prompt_tokens
        if remaining < 1:
            raise ValueError(
                "The conversation has filled the model context "
                f"({prompt_tokens} prompt tokens, {context} context tokens)."
            )
        return remaining

    def blocked_token_ids(self, enabled: bool) -> tuple[int, ...]:
        """Return cached CJK vocabulary IDs only when this call enables it.

        Parameters
        ----------
        enabled: bool
            Current call's decision to suppress unrequested CJK script.

        Returns
        -------
        tuple[int, ...]
            Tokens to suppress, or an empty tuple.

        """

        if not enabled:
            return ()
        if self._cjk_token_ids is None:
            self._cjk_token_ids = _cjk_token_ids(self.tokenizer)
        return self._cjk_token_ids

    def generate(
        self, tokens: list[int], settings: GenerationSettings, call: CallState,
    ) -> BackendResult:
        """Execute one call in a concrete backend.

        Parameters
        ----------
        tokens: list[int]
            Formatted prompt token IDs.
        settings: GenerationSettings
            Immutable settings with a resolved numeric output allowance.
        call: CallState
            Current call's execution services.

        Returns
        -------
        BackendResult
            Generated text and native termination/count observations.

        Raises
        ------
        NotImplementedError
            If the abstract resource container is used for inference.

        """

        raise NotImplementedError("Select an MLX or Torch backend runtime.")

    def close(self) -> None:
        """Release resources once and request applicable backend cleanup.

        Notes
        -----
        References are cleared before cleanup. Cleanup errors propagate, and
        no caller-owned trace sink is closed.

        """

        if self.model is None and self.tokenizer is None:
            return
        self.model = None
        self.tokenizer = None
        self.mlx_config = None
        self._cjk_token_ids = None
        gc.collect()
        if self.backend == BACKEND_MLX:
            import_module("mlx.core").clear_cache()
        elif self.device == "cuda":
            import_module("torch").cuda.empty_cache()
        elif self.device == "mps":
            import_module("torch").mps.empty_cache()


class MLXBackend(BackendRuntime):
    """Run the existing MLX streaming sampler using per-call services.

    Parameters
    ----------
    model_id: str
        Requested model identifier or path.

    """

    def __init__(self, model_id: str) -> None:
        """Initialize empty MLX resources for the selected model.

        Parameters
        ----------
        model_id: str
            Requested model identifier or path.

        """

        super().__init__(model_id, "mlx")

    def generate(
        self, tokens: list[int], settings: GenerationSettings, call: CallState,
    ) -> BackendResult:
        """Stream one response with the preserved MLX sampling policy.

        Parameters
        ----------
        tokens: list[int]
            Formatted prompt token IDs.
        settings: GenerationSettings
            Resolved generation settings.
        call: CallState
            Current call's callbacks, cancellation, trace, and suppression.

        Returns
        -------
        BackendResult
            Decoded text with native finish reason and generated-token count.

        """

        mlx_lm = import_module("mlx_lm")
        sampling = import_module("mlx_lm.sample_utils")
        values = {**defaults("mlx"), **dict(settings.sampling)}
        active = active_sampling(values, "mlx", settings.temperature)
        filters = {key: active[key] for key in FILTERS if key in active}
        if "seed" in active:
            sampler = mlx_sampler(
                import_module("mlx.core"), sampling,
                settings.temperature, active,
            )
        else:
            sampler = sampling.make_sampler(
                temp=settings.temperature, **filters
            )
        penalty_options = {
            key: value for key, value in active.items()
            if key.endswith(("_penalty", "_context_size"))
        }
        processors = (
            list(sampling.make_logits_processors(**penalty_options))
            if penalty_options else []
        )
        if call.blocked_token_ids:
            processors.append(_mlx_token_blocker(call.blocked_token_ids))
        options: dict[str, object] = {}
        if processors:
            options["logits_processors"] = processors
        parts: list[str] = []
        generated = 0
        finish_reason = None
        monitor = call.repetition
        # Collect IDs for tracing independently of repetition detection.
        traced_ids: list[int | None] | None = (
            [] if call.trace.include_token_ids else None
        )
        observed_ids: list[int] = []
        complete = False
        text = None
        stream = mlx_lm.stream_generate(
            self.model,
            self.tokenizer,
            prompt=tokens,
            max_tokens=settings.max_new_tokens,
            sampler=sampler,
            **options,
        )
        try:
            try:
                for response in stream:
                    # Retain observations before invoking caller callbacks.
                    # The terminal response also carries a native token ID.
                    generated += 1
                    parts.append(response.text)
                    finish_reason = response.finish_reason
                    token = getattr(response, "token", None)
                    if traced_ids is not None:
                        traced_ids.append(token if type(token) is int
                                          else None)
                    if finish_reason is not None:
                        complete = True
                    call.count(0, 1)
                    if call.token_callback is not None and response.text:
                        call.token_callback(response.text)
                    if call.stopped():
                        complete = True
                        raise GenerationCancelled("Stopped by the user.")
                    if (monitor is not None and monitor.unavailable is None
                            and finish_reason is None):
                        if type(token) is not int:
                            monitor.disable(
                                "Generated token ID is unavailable."
                            )
                        else:
                            observed_ids.append(token)
                            if monitor.observe(token):
                                finish_reason = "repetition"
                                break
                complete = True
            finally:
                close = getattr(stream, "close", None)
                if callable(close):
                    close()
            text = "".join(parts)
            if finish_reason == "repetition":
                # stream_generate finalizes its own detokenizer only at
                # native EOS/length. Replay IDs locally to flush pending
                # bytes after a repetition stop, without extra inference.
                detokenizer = self.tokenizer.detokenizer
                for token in observed_ids:
                    detokenizer.add_token(token)
                detokenizer.finalize()
                finalized = detokenizer.text
                if isinstance(finalized, str) and finalized.startswith(text):
                    remainder = finalized[len(text):]
                    text = finalized
                    if remainder and call.token_callback is not None:
                        call.token_callback(remainder)
                elif isinstance(finalized, str) and finalized:
                    text = finalized
        finally:
            # A failed stream can expose fewer IDs than it generated. Keep
            # only the yielded observations and label their coverage.
            if generated or complete:
                call.observation.result = BackendResult(
                    text if text is not None else "".join(parts),
                    finish_reason, generated, "generated_tokens",
                )
                call.observation.count_complete = complete
                call.record_tokens(len(tokens), traced_ids)
        return call.observation.result



class TorchBackend(BackendRuntime):
    """Run the existing Torch generation path without shared call settings.

    Parameters
    ----------
    model_id: str
        Requested model identifier or path.

    """

    def __init__(self, model_id: str) -> None:
        """Initialize empty Torch resources for the selected model.

        Parameters
        ----------
        model_id: str
            Requested model identifier or path.

        """

        super().__init__(model_id, "torch")

    def generate(
        self, tokens: list[int], settings: GenerationSettings, call: CallState,
    ) -> BackendResult:
        """Generate one response while preserving native configuration.

        Accept both tensor and structured generation results. Add call-local
        token exclusions to the native suppression list without mutating it.

        Parameters
        ----------
        tokens: list[int]
            Formatted prompt token IDs.
        settings: GenerationSettings
            Resolved generation settings.
        call: CallState
            Current call's execution services.

        Returns
        -------
        BackendResult
            Decoded response, finish reason, and generated token-ID count.

        """

        torch = import_module("torch")
        inputs = torch.tensor([tokens], dtype=torch.long, device=self.device)
        options: dict[str, object] = {
            "input_ids": inputs,
            "attention_mask": torch.ones_like(inputs),
            "max_new_tokens": settings.max_new_tokens,
            "do_sample": settings.temperature > 0,
            "pad_token_id": self.tokenizer.eos_token_id,
        }
        if settings.temperature > 0:
            options["temperature"] = settings.temperature
        # Override managed values only; leave EOS, cache, and all other native
        # configuration fields to Transformers. Explicitly disable min-p
        # rather than relying on None to override an existing native value.
        native = dict(settings.sampling)
        for key, value in native.items():
            if key == "seed" or key not in NATIVE_SAMPLING_KEYS:
                continue
            if settings.temperature == 0 and key in FILTERS:
                # A native model may itself configure a stochastic filter.
                # Use the greedy defaults, not the inactive user overrides.
                value = defaults("torch")[key]
            if value is None:
                if _config_value(
                    getattr(self.model, "generation_config", None), key
                ) is None:
                    continue
                value = 0.0
            options[key] = value
        if call.blocked_token_ids:
            # Preserve model exclusions when adding the call-local mask.
            native_suppression = _config_value(
                getattr(self.model, "generation_config", None),
                "suppress_tokens",
            ) or ()
            options["suppress_tokens"] = list(dict.fromkeys(
                (*native_suppression, *call.blocked_token_ids)
            ))
        monitor = call.repetition
        monitoring = monitor is not None and monitor.unavailable is None
        eos = getattr(
            getattr(self.model, "generation_config", None),
            "eos_token_id", None
        )
        if eos is None:
            eos = self.tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        cursor = len(tokens)
        latest = None
        retain_snapshot = (
            call.trace.include_token_ids or call.usage_callback is not None
        )
        if call.stop_requested is not None or monitoring:

            def stop(input_ids, scores, **kwargs):
                """Stop for cancellation or detected phase-local repetition.

                Parameters
                ----------
                input_ids: torch.Tensor
                    Prompt and generated token IDs for each sequence.
                scores: torch.Tensor
                    Unused next-token scores.
                **kwargs: object
                    Additional backend arguments, unused.

                Returns
                -------
                torch.Tensor
                    One Boolean cancellation value per sequence.

                """

                nonlocal cursor, latest
                if retain_snapshot:
                    latest = input_ids
                stopped = call.stopped()
                if not stopped and monitoring:
                    if input_ids.shape[0] != 1:
                        monitor.disable("Multiple decoding sequences.")
                    elif (monitor.unavailable is None and
                          input_ids.shape[1] - len(tokens) <
                          settings.max_new_tokens):
                        new = input_ids[0, cursor:].tolist()
                        cursor = input_ids.shape[1]
                        if not new or new[-1] not in eos_ids:
                            for token in new:
                                if monitor.observe(token):
                                    stopped = True
                                    break
                return torch.full(
                    (input_ids.shape[0],), stopped,
                    dtype=torch.bool, device=input_ids.device,
                )

            options["stopping_criteria"] = [stop]
        seed = native.get("seed") if settings.temperature > 0 else None
        generated = None
        text = None
        finish_reason = None
        source = "generated_token_ids"
        complete = False
        try:
            try:
                with (
                    torch_rng(torch, self.device, seed),
                    torch.inference_mode(),
                ):
                    output = self.model.generate(**options)
            except BaseException:
                # A failed native call has no returned sequence. A stopping
                # criterion may already have exposed a partial snapshot.
                # Diagnostic decoding must not replace the original error.
                if latest is not None:
                    try:
                        generated = latest[0, len(tokens):].tolist()
                    except Exception as error:
                        call.observation.note_error("token_extraction", error)
                    else:
                        source = "stopping_criteria_token_ids"
                        text = self._diagnostic_text(generated, call)
                raise
            # Structured results expose the same sequence tensor. Extract
            # available IDs before checking cooperative cancellation.
            sequences = (
                output["sequences"] if isinstance(output, Mapping)
                else output
            )
            generated = sequences[0, len(tokens):].tolist()
            complete = True
            try:
                cancelled = call.stopped()
            except BaseException:
                text = self._diagnostic_text(generated, call)
                raise
            ended_with_eos = bool(generated) and generated[-1] in eos_ids
            reached_budget = len(generated) >= settings.max_new_tokens
            if not cancelled or ended_with_eos or reached_budget:
                finish_reason = (
                    "length" if reached_budget and not ended_with_eos
                    else "stop"
                )
            if monitor is not None and monitor.detected:
                finish_reason = "repetition"
            if cancelled:
                # Stop still propagates if diagnostic decoding or a usage
                # observer fails. Neither failure makes this a usable reply.
                text = self._diagnostic_text(generated, call)
                raise GenerationCancelled("Stopped by the user.")
            try:
                text = self.tokenizer.decode(
                    generated, skip_special_tokens=True
                )
            except BaseException:
                self._diagnostic_count(generated, call)
                raise
            call.count(0, len(generated))
            if call.token_callback is not None and isinstance(text, str):
                call.token_callback(text)
        finally:
            if generated is not None:
                call.observation.result = BackendResult(
                    text, finish_reason, len(generated), source,
                )
                call.observation.count_complete = complete
                call.record_tokens(len(tokens), generated)
        return call.observation.result

    @staticmethod
    def _diagnostic_count(ids: list[int], call: CallState) -> None:
        """Report observed tokens without masking an existing failure.

        Parameters
        ----------
        ids: list[int]
            Available generated sequence or last exposed prefix.
        call: CallState
            Current call's usage consumer and diagnostic observations.

        """

        try:
            call.count(0, len(ids))
        except (Exception, GenerationCancelled) as error:
            call.observation.note_error("usage_callback", error)

    def _diagnostic_text(
        self, ids: list[int], call: CallState,
    ) -> str | None:
        """Retain available usage and decode rejected output for the trace.

        Parameters
        ----------
        ids: list[int]
            Available generated sequence or last exposed prefix.
        call: CallState
            Current call's diagnostic sink and usage consumer.

        Returns
        -------
        str or None
            Available decoded text, or None when tracing omits content or
            decoding fails. Secondary errors remain diagnostic only.

        """

        self._diagnostic_count(ids, call)
        if call.trace.include_content:
            try:
                return self.tokenizer.decode(ids, skip_special_tokens=True)
            except Exception as error:
                call.observation.note_error("decode", error)
        return None


def load_backend(
    model_id: str,
    backend: str,
    *,
    allow_download: bool = True,
    revision: str | None = None,
    trace: TraceSink | None = None,
) -> BackendRuntime:
    """Load the selected backend once using the existing source policy.

    Parameters
    ----------
    model_id: str
        Model identifier or local directory.
    backend: str
        Already selected ``mlx`` or ``torch`` backend.
    allow_download: bool, optional
        Whether missing files may be downloaded. Defaults to True.
    revision: str | None, optional
        Requested branch, tag, or commit. Defaults to ``None``.
    trace: TraceSink | None, optional
        Loading-operation sink only. Defaults to a null sink.

    Returns
    -------
    BackendRuntime
        Loaded model, tokenizer, metadata, and reusable caches.

    Raises
    ------
    ValueError
        If the identifier, backend, or download policy is invalid.
    RuntimeError
        If the selected MLX backend lacks Metal support.

    Notes
    -----
    Backend/import/loading errors propagate. A generic behavior selection
    does not bypass unsupported architectures or the remote-code policy.

    """

    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Enter a Hugging Face model ID or local model path.")
    if backend not in ("mlx", "torch"):
        raise ValueError("Select the mlx or torch backend before loading.")
    _check_bool(allow_download, "allow_download")
    sink = trace if trace is not None else NullTraceLogger()
    runtime = MLXBackend(model_id) if backend == "mlx" else TorchBackend(
        model_id
    )
    runtime.requested_revision = revision
    try:
        with sink.span(
            "model.chat.load", component="chat",
            data={
                "model_id": model_id, "backend": backend,
                "allow_download": allow_download,
                "requested_revision": revision,
            },
        ):
            source_path = Path(model_id).expanduser()
            source = str(source_path) if source_path.is_dir() else model_id
            if not allow_download and not source_path.is_dir():
                source = str(cached_model_snapshot(source, revision=revision))
                revision = None
            runtime.model_source = source
            if backend == "mlx":
                mx = import_module("mlx.core")
                if not mx.metal.is_available():
                    raise RuntimeError("MLX Metal is not available.")
                mlx_lm = import_module("mlx_lm")
                if allow_download and not source_path.is_dir():
                    # MLX-LM's pinned loader resolves the snapshot internally.
                    # Resolve it once here so metadata and weights share the
                    # exact directory, even if a branch moves during loading.
                    utils = import_module("mlx_lm.utils")
                    source = str(utils._download(source, revision=revision))
                    revision = None
                    runtime.model_source = source
                model, tokenizer, config = mlx_lm.load(
                    source,
                    tokenizer_config={"trust_remote_code": False},
                    return_config=True,
                    revision=revision,
                )
                runtime.model = model
                runtime.tokenizer = tokenizer
                runtime.mlx_config = config
                runtime.device = "metal"
            else:
                torch = import_module("torch")
                transformers = import_module("transformers")
                tokenizer = transformers.AutoTokenizer.from_pretrained(
                    source, local_files_only=not allow_download,
                    revision=revision, trust_remote_code=False,
                )
                model = transformers.AutoModelForCausalLM.from_pretrained(
                    source, local_files_only=not allow_download,
                    revision=revision, trust_remote_code=False, dtype="auto",
                )
                runtime.device = torch_device(
                    torch.cuda.is_available(),
                    torch.backends.mps.is_available(),
                )
                runtime.model = model
                runtime.tokenizer = tokenizer
                model.to(runtime.device)
                model.eval()
            config = runtime.mlx_config if backend == "mlx" else getattr(
                runtime.model, "config", None
            )
            commit = _config_value(config, "_commit_hash")
            path = Path(source)
            if path.parent.name == "snapshots":
                commit = path.name
            if (
                isinstance(commit, str)
                and re.fullmatch(r"[0-9a-fA-F]{40}", commit)
            ):
                runtime.resolved_revision = commit.lower()
            _inspect_native_sampling(runtime, source, allow_download)
            sink.emit(
                "model.chat.resolved", component="chat",
                data={
                    "model_id": model_id, "model_source": source,
                    "requested_revision": runtime.requested_revision,
                    "loaded_revision": revision,
                    "resolved_revision": runtime.resolved_revision,
                    "backend": backend, "device": runtime.device,
                    "native_sampling": dict(runtime.native_sampling),
                    "sampling_diagnostics": list(
                        runtime.sampling_diagnostics
                    ),
                },
            )
        return runtime
    except BaseException as error:
        try:
            runtime.close()
        except Exception as cleanup_error:
            error.add_note(f"Model cleanup also failed: {cleanup_error}")
        raise


def _inspect_native_sampling(
    runtime: BackendRuntime, source: str, allow_download: bool,
) -> None:
    """Capture model recommendations without consulting a mutable revision.

    Parameters
    ----------
    runtime: BackendRuntime
        Actual loaded model and tokenizer, before publication to a caller.
    source: str
        Path or model identifier passed to the native loader.
    allow_download: bool
        Loading policy; this inspection itself never permits downloads.

    Notes
    -----
    Torch's actual generation_config remains authoritative for native values.
    Exact JSON metadata distinguishes explicitly provided values equal to the
    library defaults. When unavailable, nondefault loaded values are retained
    with an explicit weaker provenance label.

    """

    path = Path(source)
    diagnostics = []
    if not path.is_dir():
        if (
            runtime.backend == "torch" and allow_download
            and source == runtime.model_id and runtime.resolved_revision
        ):
            try:
                path = cached_model_snapshot(
                    runtime.model_id, revision=runtime.resolved_revision
                )
            except OSError:
                pass
    exact = path.is_dir()
    recommendations = {}
    if exact:
        metadata = path / "generation_config.json"
        try:
            data = json.loads(metadata.read_text(encoding="utf-8"))
            if not isinstance(data, dict):
                raise ValueError("Expected a JSON object.")
            recommendations.update(data)
        except FileNotFoundError:
            pass
        except (ValueError, OSError) as error:
            diagnostics.append(f"Cannot inspect generation config: {error}")
    else:
        diagnostics.append("Exact generation configuration is unavailable.")
    explicit = set(recommendations)
    # Validate raw recommendations before considering values normalized by
    # the native loader. An invalid explicit recommendation must not acquire
    # a new, apparently valid provenance merely because a loader repaired it.
    raw_accepted, rejected = model_defaults(
        recommendations, runtime.backend,
        vocabulary_size=runtime.vocabulary_size,
    )
    diagnostics.extend(rejected)
    recommendations = raw_accepted
    if runtime.backend == "torch":
        native = getattr(runtime.model, "generation_config", None)
        backend_defaults = defaults("torch")
        for name in NATIVE_SAMPLING_KEYS - {"seed"}:
            value = _config_value(native, name)
            if type(value) in (bool, int, float, str) and (
                name in raw_accepted or (
                    name not in explicit
                    and value != backend_defaults.get(name)
                )
            ):
                recommendations[name] = value
    accepted, rejected = model_defaults(
        recommendations, runtime.backend,
        vocabulary_size=runtime.vocabulary_size,
    )
    runtime.native_sampling = accepted
    runtime.native_sampling_sources = {
        key: (
            "model_native" if key in explicit or runtime.backend == "mlx"
            else "loaded_native"
        )
        for key in accepted
    }
    runtime.sampling_diagnostics = (*diagnostics, *rejected)
