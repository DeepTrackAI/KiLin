"""Expose independent local LLM generation and metadata inspection.

Create a loaded LLM with ``create_llm`` and supply explicit messages to
``generate``. A ``ChatSession`` may borrow the same LLM to manage conversation
history separately. The creator closes the LLM after all borrowers finish.

``GenerationSettings`` and class parameter schemas can be inspected without
loading a backend. ``describe_llm`` supplements them with cached metadata.
Explicit registries permit behavioral-family extensions while unfamiliar
compatible models retain a deterministic ``GenericLLM`` fallback.

Key Features
------------
- Independent generation with explicit messages and per-call execution state.
- Immutable settings, generation observations, and model descriptions.
- Metadata-only parameter inspection and explicit behavior registration.

Module Structure
----------------
- ``_core``: ``LLM`` and ``GenericLLM``, which run a generation.
- ``_profiles``: the classes for model families that KíLín knows.
- ``_registry``: load a model or describe a cached one, and choose its class.
- ``_types``: records of settings, models and results.
- ``_sampling``: defaults and validation of the native sampling parameters.
- ``_preferences``: the model settings that a project saves.
- ``_inspection``: values and their sources, for a settings editor.
- ``_backends``: load a model and generate with MLX or Torch.
- ``_rng``: random numbers from a seed, on both backends.
- ``_repetition``: detect that a model repeats itself.
- ``_helpers``: shared validation, and the check for unrequested Chinese,
  Japanese and Korean script.

This initializer re-exports the supported public API through ``__all__``.

Examples
--------
>>> from kilin.llm import GenerationSettings, GenericLLM
>>> settings = GenerationSettings(temperature=0.6)
>>> settings.updated({"thinking": True}).thinking
True
>>> GenericLLM.parameter_schema()[0].name
'thinking'

"""

from ._core import GenericLLM, LLM
from ._inspection import inspect_llm_settings
from ._preferences import (
    read_llm_settings, read_llm_overrides, write_llm_overrides,
)
from ._profiles import Qwen3LLM, Qwen38LLM
from ._registry import LLMRegistry, create_llm, describe_llm
from ._types import (
    GenerationParameter,
    GenerationResult,
    GenerationSettings,
    ModelDescriptor,
    ModelSignature,
)

__all__ = [
    "LLM",
    "GenericLLM",
    "read_llm_settings",
    "read_llm_overrides",
    "write_llm_overrides",
    "Qwen3LLM",
    "Qwen38LLM",
    "create_llm",
    "describe_llm",
    "inspect_llm_settings",
    "LLMRegistry",
    "GenerationParameter",
    "GenerationSettings",
    "GenerationResult",
    "ModelSignature",
    "ModelDescriptor",
]
