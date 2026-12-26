"""Run source-card generation with an independent, project-selected model.

Source-card generation is an indexing activity, not a conversation turn. The
model, thinking mode, temperature, and output cap are loaded from core-owned
project settings, independently of both the answering and routing sessions.
A generator loads its model only for the first requested card, reuses the
LLM for subsequent cards, and releases it at the end of the batch.

This module does not choose source kinds, compose scientific-paper prompts,
or determine which cards need rebuilding. The registered scientific-paper
registered card kind supplies its prompts. The indexing coordinator calls
this adapter only for pending sources; index search loads no model.

Key Features
------------

- **Lazy, isolated inference**

    Load a separate LLM only when a generation call is made.

- **Complete responses**

    Reject incomplete replies through shared completion validation.

- **Explicit lifecycle**

    A context manager releases the loaded model even if generation fails.

Module Structure
----------------

- ``SourceCardGenerator``

    Run one or several prompted generations with validated project settings.

Examples
--------
>>> from kilin.model_settings import default_source_card_generation_settings
>>> from kilin.retrievals.source_cards.generation import SourceCardGenerator
>>> settings = default_source_card_generation_settings("torch")
>>> generator = SourceCardGenerator(settings, backend="torch",
...                                 allow_download=False)
>>> generator.close()  # No model was loaded.

"""

from __future__ import annotations

from collections.abc import Callable
from typing import Self

from kilin._model_completion import require_complete_reply, strip_thinking
from kilin.llm import LLM, create_llm
from kilin.model_settings import SourceCardGenerationSettings
from kilin.runtime import BACKEND_MLX, BACKEND_TORCH
from kilin.trace_logging import TraceSink

__all__ = ["SourceCardGenerator"]


class SourceCardGenerator:
    """Manage an isolated model session for a source-card generation batch.

    Parameters
    ----------
    settings: SourceCardGenerationSettings
        Validated model and generation settings from the KíLín core.
    backend: str
        Selected backend, ``mlx`` or ``torch``; ``auto`` is not accepted.
    allow_download: bool
        Project's existing model-download policy. No separate setting may
        override a project-wide restriction on downloading models.
    trace: TraceSink | None, optional
        Optional caller-owned trace sink. Defaults to ``None``.
    llm_factory: Callable[..., LLM] | None, optional
        Optional model construction adapter for deterministic tests. The
        default is ``create_llm``. Defaults to ``None``.
    seed: int | None, optional
        Seed of the project. Above temperature zero, every card is sampled
        with it, so the same source gives the same card again, whatever
        other cards are made. Defaults to ``None``, native randomness.

    Notes
    -----
    Construction and entering the context do not load a model. The first
    ``generate`` call loads a dedicated LLM. Consecutive calls reuse its
    weights, while each call supplies independent messages. Exiting the
    context releases the LLM, even if generation raises. The generator
    cannot be reused after ``close``.

    The input-token budget is enforced by each card-kind prompt builder, not
    by tokenization in this adapter. The output limit is enforced
    through ``LLM.generate`` and completion validation.

    """

    def __init__(
        self,
        settings: SourceCardGenerationSettings,
        *,
        backend: str,
        allow_download: bool,
        trace: TraceSink | None = None,
        llm_factory: Callable[..., LLM] | None = None,
        seed: int | None = None,
    ) -> None:
        """Validate settings without loading a language model.

        Parameters
        ----------
        settings: SourceCardGenerationSettings
            Configured model and inference parameters.
        backend: str
            Explicit selected calculation backend.
        allow_download: bool
            Effective project download policy.
        trace: TraceSink | None, optional
            Caller-owned trace sink. Defaults to ``None``.
        llm_factory: Callable[..., LLM] | None, optional
            Model construction adapter for tests. Defaults to ``None``.
        seed: int | None, optional
            Seed for sampled cards. Defaults to ``None``.

        Raises
        ------
        ValueError
            If configuration, backend, or download policy is invalid.

        """

        if not isinstance(settings, SourceCardGenerationSettings):
            raise ValueError("Expected SourceCardGenerationSettings.")
        settings.__post_init__()
        if backend not in (BACKEND_MLX, BACKEND_TORCH):
            raise ValueError("Source-card backend must be 'mlx' or 'torch'.")
        if type(allow_download) is not bool:
            raise ValueError("allow_download must be a boolean.")
        if llm_factory is not None and not callable(llm_factory):
            raise ValueError("llm_factory must be callable.")
        self.settings = settings
        self.backend = backend
        self.allow_download = allow_download
        self.trace = trace
        self.seed = seed
        self._llm_factory = (
            create_llm if llm_factory is None else llm_factory
        )
        self._llm: LLM | None = None
        self._closed = False

    def __enter__(self) -> Self:
        """Enter a generation batch without loading its model.

        Returns
        -------
        SourceCardGenerator
            This generator, for use within a context manager.

        Raises
        ------
        RuntimeError
            If the generator has already been closed.

        """

        if self._closed:
            raise RuntimeError("Source-card generator is closed.")
        return self

    def __exit__(
        self, exception_type: object, exception: object, traceback: object
    ) -> None:
        """Release the generation model on normal or exceptional exit.

        Parameters
        ----------
        exception_type: object
            Context-manager exception type, if any.
        exception: object
            Context-manager exception value, if any.
        traceback: object
            Context-manager traceback, if any.

        """

        self.close()

    def generate(self, system: str, prompt: str) -> str:
        """Generate one complete card response without conversation state.

        Parameters
        ----------
        system: str
            Card-kind-owned system instructions. Surrounding whitespace is
            removed before generation.
        prompt: str
            Card-kind-owned prompt containing selected source passages, with
            surrounding whitespace removed.

        Returns
        -------
        str
            Complete model reply, with thinking content removed.

        Raises
        ------
        ValueError
            If either prompt is empty.
        RuntimeError
            If the generator was already closed.
        IncompleteModelResponse
            If output is empty, incomplete, or truncated.

        Notes
        -----
        Each model call has its own temporary system/user messages.
        Original source data must be treated as untrusted prompt content by
        the registered card-kind prompt builder.

        """

        if self._closed:
            raise RuntimeError("Source-card generator is closed.")
        if not isinstance(system, str) or not system.strip():
            raise ValueError("Source-card system prompt must be nonempty.")
        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Source-card input prompt must be nonempty.")
        if self._llm is None:
            self._llm = self._llm_factory(
                self.settings.model_id,
                backend=self.backend,
                thinking=self.settings.thinking,
                temperature=self.settings.temperature,
                max_new_tokens=self.settings.max_new_tokens,
                allow_download=self.allow_download,
                trace=self.trace,
                block_unrequested_cjk=False,
            )
        result = self._llm.generate(
            [
                {"role": "system", "content": system.strip()},
                {"role": "user", "content": prompt.strip()},
            ],
            settings=(
                {"seed": self.seed}
                if self.seed is not None and self.settings.temperature > 0
                else None
            ),
            trace=self.trace,
            inherit_sampling=False,
            language_context=(),
        )
        require_complete_reply(
            result.text, result.finish_reason,
            prompt_opens_thinking=result.prompt_opens_thinking,
        )
        return strip_thinking(result.text)

    def close(self) -> None:
        """Close the loaded model and prevent further generation requests.

        Notes
        -----
        Calling close before any generation performs no model operations.
        Closing more than once is safe. The caller owns any trace sink.

        """

        self._closed = True
        llm = self._llm
        self._llm = None
        if llm is not None:
            llm.close()
