"""Describe built-in model families and their advisory sampling profiles.

Profiles use declared model architecture and corroborating identity. A
suggestive name alone never establishes a model's behavior. Template probes
are advisory: a detected switch is evidence of prompt control, not of
observed reasoning. No weights or network access are required.

Key Features
------------
- Built-in Qwen3 and Qwen3.8 behavioral classes.
- Mode-specific sampling recommendations from published model cards.
- Shared metadata-only thinking-switch inspection.

Module Structure
----------------
``Qwen3LLM`` and ``Qwen38LLM`` implement matching and recommendation hooks.
``cached_chat_template`` reads the template of a cached model, and
``thinking_switch`` inspects one using a sandboxed renderer.

Examples
--------
>>> from kilin.llm import ModelSignature, Qwen3LLM
>>> Qwen3LLM.matches(ModelSignature("example/model", "mlx", "qwen3"))
True
>>> Qwen3LLM.recommended_sampling(True, "mlx")["top_p"]
0.95

"""

from __future__ import annotations

import json
from functools import lru_cache
import re
from pathlib import Path

from ._core import GenericLLM
from ._types import ModelSignature

__all__ = ["Qwen3LLM", "Qwen38LLM"]


@lru_cache(maxsize=128)
def thinking_switch(template: str | None) -> bool | None:
    """Probe a cached chat template without loading a tokenizer or weights.

    Parameters
    ----------
    template: str | None
        Actual template text, or None when unavailable.

    Returns
    -------
    bool | None
        Whether toggling the switch changes the prompt; None if unknown.

    """

    if not template:
        return None
    try:
        from jinja2.ext import loopcontrols
        from jinja2.sandbox import ImmutableSandboxedEnvironment

        environment = ImmutableSandboxedEnvironment(
            trim_blocks=True, lstrip_blocks=True, extensions=[loopcontrols]
        )
        environment.filters["tojson"] = lambda value, **_: json.dumps(value)
        environment.globals["raise_exception"] = _raise_template_error
        environment.globals["strftime_now"] = lambda _: "1 January 2026"
        compiled = environment.from_string(template)
        prompts = {
            compiled.render(
                messages=[{"role": "user", "content": "Hi"}],
                add_generation_prompt=True, enable_thinking=switch,
            )
            for switch in (True, False)
        }
        return len(prompts) == 2
    except Exception:  # pylint: disable=broad-exception-caught
        return None


def _raise_template_error(message: str) -> None:
    """Raise a template diagnostic rather than inventing a probe result.

    Parameters
    ----------
    message: str
        Diagnostic emitted by the template.

    Raises
    ------
    ValueError
        Always.

    """

    raise ValueError(message)


def cached_chat_template(snapshot: Path) -> str:
    """Return a cached model's chat template, or "" when it has none.

    The same files the Hugging Face tokenizer reads, in its order:
    ``chat_template.jinja``, ``chat_template.json``, then the
    ``chat_template`` in ``tokenizer_config.json`` (the "default" one when
    several are named).

    Parameters
    ----------
    snapshot: pathlib.Path
        One snapshot folder of a cached model.

    Returns
    -------
    str
        The template text, or "" when none can be read.

    """

    try:
        jinja = snapshot / "chat_template.jinja"
        if jinja.is_file():
            return jinja.read_text(encoding="utf-8")
        for name in ("chat_template.json", "tokenizer_config.json"):
            path = snapshot / name
            if not path.is_file():
                continue
            value = json.loads(path.read_text(encoding="utf-8"))
            template = value.get("chat_template")
            if isinstance(template, list):
                template = next(
                    (
                        item.get("template")
                        for item in template
                        if isinstance(item, dict)
                        and item.get("name") == "default"
                    ),
                    None,
                )
            if isinstance(template, str):
                return template
    except (OSError, ValueError, AttributeError):
        return ""
    return ""


class Qwen3LLM(GenericLLM):
    """Recognize the original Qwen3 causal model architecture.

    Mode-dependent recommendations are used only with a detected thinking
    switch. This avoids applying hybrid-model assumptions to a fixed-mode
    derivative merely because it shares an architecture.

    """

    @classmethod
    def matches(cls, signature: ModelSignature) -> bool:
        """Match explicit Qwen3 architecture evidence.

        Parameters
        ----------
        signature: ModelSignature
            Available model architecture and template evidence.

        Returns
        -------
        bool
            Whether the model type, or without one the architecture, is Qwen3.

        """

        return signature.model_type == "qwen3" or (
            signature.model_type is None
            and "Qwen3ForCausalLM" in signature.architectures
        )

    @classmethod
    def recommended_native_temperature(cls, thinking: bool) -> float:
        """Return Qwen3's published native temperature.

        Parameters
        ----------
        thinking: bool
            Effective thinking mode.

        Returns
        -------
        float
            Advisory value; it does not replace the project's temperature.

        """

        return 0.6 if thinking else 0.7

    @classmethod
    def recommended_sampling(cls, thinking: bool, backend: str) -> dict:
        """Return the supported sampling subset of Qwen's recommendation.

        Parameters
        ----------
        thinking: bool
            Effective thinking mode.
        backend: str
            Selected native backend.

        Returns
        -------
        dict
            Sparse recommendations; project temperature is never replaced.

        """

        # https://huggingface.co/Qwen/Qwen3-8B (Best Practices)
        return {"top_p": 0.95 if thinking else 0.8,
                "top_k": 20, "min_p": 0.0}


class Qwen38LLM(Qwen3LLM):
    """Recognize Qwen3.8 using architecture and corroborating model ID.

    Qwen3.8 may reuse the Qwen3.5 configuration family. That architecture
    alone is insufficient to identify a Qwen3.8 derivative.

    """

    @classmethod
    def matches(cls, signature: ModelSignature) -> bool:
        """Require both Qwen3.8 identity and compatible architecture.

        Parameters
        ----------
        signature: ModelSignature
            Available model architecture and template evidence.

        Returns
        -------
        bool
            Whether both the model type and the model's name fit.

        """

        architecture = signature.model_type in (
            "qwen3_5", "qwen3_8", "qwen3_5_text", "qwen3_8_text",
        )
        identity = re.search(
            r"(?:^|[/_-])qwen3[._-]8(?:$|[/_-])",
            signature.model_id, flags=re.IGNORECASE,
        )
        return architecture and identity is not None

    @classmethod
    def recommended_native_temperature(cls, thinking: bool) -> float:
        """Return Qwen3.8's published native temperature.

        Parameters
        ----------
        thinking: bool
            Effective thinking mode.

        Returns
        -------
        float
            Advisory value; it does not replace the project's temperature.

        """

        return 1.0 if thinking else 0.7

    @classmethod
    def recommended_sampling(cls, thinking: bool, backend: str) -> dict:
        """Return Qwen3.8's supported mode-specific recommendations.

        Parameters
        ----------
        thinking: bool
            Effective thinking mode.
        backend: str
            Selected native execution backend.

        Returns
        -------
        dict
            Sparse recommendations; project temperature is never replaced.

        """

        # https://huggingface.co/Qwen/Qwen3.8-27B (Best Practices)
        values = super().recommended_sampling(thinking, backend)
        values["repetition_penalty"] = 1.0
        if backend == "mlx":
            values["presence_penalty"] = 0.0 if thinking else 1.5
        return values
