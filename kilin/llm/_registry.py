"""Select LLM behavior from explicit signatures with a generic fallback.

Selection does not depend on registration order. A specialization must declare
that it recognizes available metadata; no match or several matches select the
generic implementation. Backend loading and invalid explicit configurations
remain errors. Cached descriptions are available without loading weights.

Key Features
------------
- Match explicit behavioral specializations against available model metadata.
- Select generic behavior when a unique reliable match is unavailable.
- Inspect cached descriptions without downloads or native backend imports.
- Reuse a single loaded runtime when constructing the selected LLM class.

Module Structure
----------------
``LLMRegistry`` stores explicit registrations and resolves unique matches.
``create_llm`` loads resources and selects behavior from their actual metadata.
``describe_llm`` uses optional cached files for model-free inspection.
Private helpers validate registry inputs and read JSON metadata objects.

Examples
--------
An empty registry describes its fallback without loading any weights:

>>> from kilin.llm import LLMRegistry, ModelSignature
>>> implementation, reason = LLMRegistry().select(
...     ModelSignature("example/model", "torch")
... )
>>> implementation.__name__, reason
('GenericLLM', 'generic_no_match')

"""

from __future__ import annotations

import json
from pathlib import Path
import re

from kilin.huggingface import cached_model_snapshot
from kilin.runtime import Backend, choose_backend
from kilin.trace_logging import NullTraceLogger, TraceSink

from ._backends import load_backend
from ._core import GenericLLM, LLM
from ._helpers import _check_bool
from ._profiles import Qwen3LLM, Qwen38LLM, cached_chat_template
from ._sampling import model_defaults, normalize
from ._types import GenerationSettings, ModelDescriptor, ModelSignature

__all__ = ["LLMRegistry", "create_llm", "describe_llm"]


class LLMRegistry:
    """Register behavior families without installing or managing plugins.

    Notes
    -----
    Registrations are explicit and local to this object. The caller passes it
    to ``create_llm`` or ``describe_llm``. A model-name substring alone should
    not be treated as reliable format or thinking-capability evidence.

    """

    def __init__(self) -> None:
        """Start with no specialized implementations.

        """

        self._implementations: tuple[type[LLM], ...] = ()

    def register(self, implementation: type[LLM]) -> None:
        """Register one explicit specialization with a signature matcher.

        Parameters
        ----------
        implementation: type[LLM]
            LLM subclass implementing ``matches(signature)``.

        Raises
        ------
        ValueError
            If the class is invalid, generic, or already registered.

        """

        if (
            not isinstance(implementation, type)
            or not issubclass(implementation, LLM)
            or implementation in (LLM, GenericLLM)
        ):
            raise ValueError("Register a specialized LLM subclass.")
        if implementation in self._implementations:
            raise ValueError("This LLM class is already registered.")
        self._implementations = (*self._implementations, implementation)

    def select(self, signature: ModelSignature) -> tuple[type[LLM], str]:
        """Choose a unique reliable specialization or the generic fallback.

        Parameters
        ----------
        signature: ModelSignature
            Available model identity and format evidence.

        Returns
        -------
        tuple[type[LLM], str]
            Selected class and ``matched``, ``generic_no_match``, or
            ``generic_ambiguous`` selection reason.

        Raises
        ------
        ValueError
            If the signature is invalid or a matcher returns a non-Boolean.

        Notes
        -----
        Matcher errors propagate. Registration order never resolves ambiguity.
        Generic fallback does not conceal errors from an explicitly selected
        class, its configuration, or the backend loader.

        """

        if not isinstance(signature, ModelSignature):
            raise ValueError("Selection requires a ModelSignature.")
        matches = []
        for implementation in self._implementations:
            matched = implementation.matches(signature)
            if type(matched) is not bool:
                raise ValueError("An LLM signature matcher must return bool.")
            if matched:
                matches.append(implementation)
        if len(matches) == 1:
            return matches[0], "matched"
        reason = "generic_ambiguous" if matches else "generic_no_match"
        return GenericLLM, reason


def create_llm(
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
    registry: LLMRegistry | None = None,
    **sampling: object,
) -> LLM:
    """Load one model and select behavior using its actual runtime metadata.

    Parameters
    ----------
    model_id: str
        Hugging Face model identifier or local model directory.
    backend: "auto" | "mlx" | "torch", optional
        Execution backend. Defaults to auto.
    thinking: bool, optional
        Default requested thinking value. Defaults to False.
    temperature: float, optional
        Default native sampling temperature. Defaults to ``0.0``.
    max_new_tokens: int | None, optional
        Default output limit, or ``None`` for Auto.
    allow_download: bool, optional
        Whether backend loading may download missing files. Defaults to True.
    revision: str | None, optional
        Requested branch, tag, or commit.
    trace: TraceSink | None, optional
        Loading and selection sink only; generation takes a per-call sink.
    block_unrequested_cjk: bool, optional
        Default best-effort language safeguard. Defaults to True.
    registry: LLMRegistry | None, optional
        Explicit behavior-family registry. None uses the built-in registry.
    **sampling: object
        Explicit native sampling overrides for the selected backend.

    Returns
    -------
    LLM
        Selected implementation owning one loaded backend runtime.

    Notes
    -----
    Defaults are validated before model loading. Selection reuses metadata and
    weights from that load; it never loads an extra model for matching. Errors
    in loading, matching, or selected construction propagate with owned
    resources cleaned up when possible.

    """

    selected = choose_backend(backend)
    settings = GenerationSettings(
        thinking, temperature, max_new_tokens, block_unrequested_cjk,
        sampling=normalize(sampling, selected),
    )
    _check_bool(allow_download, "allow_download")
    catalog = _registry_or_default(registry)
    runtime = load_backend(
        model_id, selected, allow_download=allow_download, revision=revision,
        trace=trace,
    )
    try:
        implementation, reason = catalog.select(runtime.signature)
        llm = implementation(
            model_id, backend=selected, **settings.to_dict(),
            allow_download=allow_download, revision=revision, _runtime=runtime,
        )
        llm.selection_reason = reason
        sink = trace if trace is not None else NullTraceLogger()
        sink.emit(
            "model.llm.selected", component="llm",
            data={
                "model_id": model_id, "backend": selected,
                "implementation": llm.descriptor.implementation,
                "selection_reason": reason,
                "resolved_revision": runtime.resolved_revision,
                "thinking_capability": llm.descriptor.thinking_capability,
            },
        )
        return llm
    except BaseException as error:
        try:
            runtime.close()
        except Exception as cleanup_error:
            error.add_note(f"Model cleanup also failed: {cleanup_error}")
        raise


def describe_llm(
    model_id: str,
    *,
    backend: Backend = "auto",
    revision: str | None = None,
    registry: LLMRegistry | None = None,
) -> ModelDescriptor:
    """Inspect cached metadata and supported parameters without loading.

    Parameters
    ----------
    model_id: str
        Model identifier or local model directory.
    backend: "auto" | "mlx" | "torch", optional
        Backend whose behavior is being described. Defaults to auto.
    revision: str | None, optional
        Exact requested cached revision when available.
    registry: LLMRegistry | None, optional
        Registry used for selection. None uses built-in behavior.

    Returns
    -------
    ModelDescriptor
        Metadata-only selection and semantic schema. Unknown metadata stays
        unknown; runtime loading revalidates using actual loaded metadata.

    Notes
    -----
    This operation never downloads model files or imports MLX/Torch. Missing or
    malformed optional metadata permits generic inspection. Backend loading
    later remains responsible for reporting unusable model files. Explicit
    backend inspection is also available on hosts that cannot execute it.

    """

    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("Enter a Hugging Face model ID or local model path.")
    selected = (backend if backend in ("mlx", "torch")
                else choose_backend(backend))
    catalog = _registry_or_default(registry)
    source = Path(model_id).expanduser()
    if not source.is_dir():
        try:
            source = cached_model_snapshot(model_id, revision=revision)
        except FileNotFoundError:
            source = None
    config = _metadata_object(source, "config.json")
    model_type = config.get("model_type")
    architectures = config.get("architectures")
    template = (cached_chat_template(source) or None
                if source is not None else None)
    vocabulary = config.get("vocab_size")
    if type(vocabulary) is not int:
        text_config = config.get("text_config")
        vocabulary = (text_config.get("vocab_size")
                      if isinstance(text_config, dict) else None)
    native, diagnostics = model_defaults(
        _metadata_object(source, "generation_config.json"), selected,
        vocabulary_size=vocabulary if type(vocabulary) is int else None,
    )
    resolved = None
    if source is not None and source.parent.name == "snapshots":
        if re.fullmatch(r"[0-9a-fA-F]{40}", source.name):
            resolved = source.name.lower()
    signature = ModelSignature(
        model_id=model_id, backend=selected,
        model_type=model_type if isinstance(model_type, str) else None,
        architectures=tuple(
            value for value in architectures if isinstance(value, str)
        ) if isinstance(architectures, (list, tuple)) else (),
        chat_template=template if isinstance(template, str) else None,
        requested_revision=revision, resolved_revision=resolved,
    )
    implementation, reason = catalog.select(signature)
    return ModelDescriptor(
        signature,
        f"{implementation.__module__}.{implementation.__qualname__}",
        reason, implementation.parameter_schema(selected),
        implementation.capability(signature),
        tuple(sorted(implementation.recommended_parameters(
            signature, False
        ).items())),
        tuple(sorted(implementation.recommended_parameters(
            signature, True
        ).items())),
        native_recommendations=tuple(sorted(native.items())),
        sampling_diagnostics=diagnostics,
        vocabulary_size=vocabulary if type(vocabulary) is int else None,
        recommended_nonthinking_temperature=(
            implementation.advisory_temperature(signature, False)
        ),
        recommended_thinking_temperature=(
            implementation.advisory_temperature(signature, True)
        ),
    )


def _registry_or_default(registry: LLMRegistry | None) -> LLMRegistry:
    """Validate an explicit registry or create the built-in registry.

    Parameters
    ----------
    registry: LLMRegistry | None
        Caller-owned selection registry.

    Returns
    -------
    LLMRegistry
        Validated registry, without global registration state.

    """

    if registry is not None and not isinstance(registry, LLMRegistry):
        raise ValueError("registry must be an LLMRegistry or None.")
    if registry is not None:
        return registry
    registry = LLMRegistry()
    registry.register(Qwen3LLM)
    registry.register(Qwen38LLM)
    return registry


def _metadata_object(source: Path | None, name: str) -> dict:
    """Read one optional JSON metadata object without network access.

    Parameters
    ----------
    source: pathlib.Path | None
        Selected cached/local directory, when available.
    name: str
        Fixed metadata filename.

    Returns
    -------
    dict
        Parsed object, or an empty mapping for absent/malformed metadata.

    """

    if source is None:
        return {}
    try:
        data = json.loads((source / name).read_text(encoding="utf-8"))
    except (FileNotFoundError, UnicodeDecodeError, json.JSONDecodeError):
        return {}
    return data if isinstance(data, dict) else {}
