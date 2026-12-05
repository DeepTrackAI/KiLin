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
execution services, while ``BackendResult`` returns native observations.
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

from collections.abc import Callable
from dataclasses import dataclass
import gc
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
from ._types import GenerationSettings, ModelSignature

__all__ = []


@dataclass(frozen=True, slots=True)
class BackendResult:
    """Return backend observations without retaining mutable last-call fields.

    Parameters
    ----------
    text: str
        Decoded generated text.
    finish_reason: str | None, optional
        Native termination reason when supplied by the backend.
    output_token_count: int | None, optional
        Actual generated-token count when available.
    output_token_count_source: str | None, optional
        Description of the counting mechanism.

    """

    text: str
    finish_reason: str | None = None
    output_token_count: int | None = None
    output_token_count_source: str | None = None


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

    """

    trace: TraceSink
    trace_turn_id: str | None = None
    token_callback: Callable[[str], None] | None = None
    stop_requested: Callable[[], bool] | None = None
    usage_callback: Callable[[int, int], None] | None = None
    blocked_token_ids: tuple[int, ...] = ()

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
        sampler = sampling.make_sampler(temp=settings.temperature)
        options: dict[str, object] = {}
        if call.blocked_token_ids:
            options["logits_processors"] = [
                _mlx_token_blocker(call.blocked_token_ids)
            ]
        parts: list[str] = []
        generated = 0
        finish_reason = None
        for response in mlx_lm.stream_generate(
            self.model,
            self.tokenizer,
            prompt=tokens,
            max_tokens=settings.max_new_tokens,
            sampler=sampler,
            **options,
        ):
            # Empty decoded fragments still represent generated tokens.
            generated += 1
            call.count(0, 1)
            parts.append(response.text)
            finish_reason = response.finish_reason
            if call.token_callback is not None and response.text:
                call.token_callback(response.text)
            if call.stopped():
                raise GenerationCancelled("Stopped by the user.")
        return BackendResult(
            "".join(parts), finish_reason, generated, "generated_tokens"
        )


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
        """Generate one response with native config inheritance unchanged.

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
        if call.blocked_token_ids:
            options["suppress_tokens"] = list(call.blocked_token_ids)
        if call.stop_requested is not None:

            def stop(input_ids, scores, **kwargs):
                """Return the current Stop predicate for every sequence.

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

                return torch.full(
                    (input_ids.shape[0],), call.stopped(),
                    dtype=torch.bool, device=input_ids.device,
                )

            options["stopping_criteria"] = [stop]
        with torch.inference_mode():
            output = self.model.generate(**options)
        if call.stopped():
            raise GenerationCancelled("Stopped by the user.")
        generated = output[0, len(tokens):].tolist()
        call.count(0, len(generated))
        eos = getattr(
            getattr(self.model, "generation_config", None),
            "eos_token_id", None
        )
        if eos is None:
            eos = self.tokenizer.eos_token_id
        eos_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
        ended_with_eos = bool(generated) and generated[-1] in eos_ids
        reached_budget = len(generated) >= settings.max_new_tokens
        finish_reason = (
            "length" if reached_budget and not ended_with_eos else "stop"
        )
        data: dict[str, object] = {
            "input_token_count": len(tokens),
            "output_token_count": len(generated),
            "generated_token_count": len(generated),
        }
        if call.trace.include_token_ids:
            stem = call.trace_turn_id or call.trace.new_id("chat-output")
            data["output_token_ids_artifact"] = call.trace.artifact(
                f"{stem}-output-token-ids", generated
            )
        call.trace.emit(
            TRACE_EVENT_LLM_CALL_OUTPUT_TOKENS,
            component="chat",
            data=data,
            turn_id=call.trace_turn_id,
        )
        text = self.tokenizer.decode(generated, skip_special_tokens=True)
        if call.token_callback is not None and isinstance(text, str):
            call.token_callback(text)
        return BackendResult(
            text, finish_reason, len(generated), "generated_token_ids"
        )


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
            sink.emit(
                "model.chat.resolved", component="chat",
                data={
                    "model_id": model_id, "model_source": source,
                    "requested_revision": runtime.requested_revision,
                    "loaded_revision": revision,
                    "resolved_revision": runtime.resolved_revision,
                    "backend": backend, "device": runtime.device,
                },
            )
        return runtime
    except BaseException as error:
        try:
            runtime.close()
        except Exception as cleanup_error:
            error.add_note(f"Model cleanup also failed: {cleanup_error}")
        raise
