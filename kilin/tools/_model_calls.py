"""Resolve tool-owned thinking policies for internal model requests.

Tools inherit the answering session unless their own ``defaults.json``
selects another policy. Machine-readable requests can opt out of thinking
explicitly, without classifying a request by its token budget.
This policy never controls router calls or user-visible ``write`` calls.

Key Features
------------

- **Tool ownership**

    Validate a supplied ``MODEL_CALLS`` section in a tool's defaults.

- **Reversible defaults**

    Select ``inherit``, ``on`` or ``off`` independently of the interface.

Module Structure
----------------

- ``ThinkingPolicy``

    The accepted inherit, on and off policy vocabulary.

- ``ModelCallSettings``

    Immutable, validated policy and thinking resolution.

- ``load_model_call_settings``

    The policy of one tool, read from its packaged defaults.

Examples
--------
>>> from kilin.tools._model_calls import ModelCallSettings
>>> ModelCallSettings().thinking_override() is None
True
>>> ModelCallSettings(thinking="off").thinking_override()
False

"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Literal, TypeAlias, get_args

from kilin.tools._defaults import (
    DefaultValues, load_tool_defaults, refuse_unread, require_section,
)

__all__ = [
    "ModelCallSettings",
    "ThinkingPolicy",
    "load_model_call_settings",
]

ThinkingPolicy: TypeAlias = Literal["inherit", "on", "off"]


@dataclass(frozen=True, slots=True)
class ModelCallSettings:
    """Control thinking for a tool's internal answering-model requests.

    Attributes
    ----------
    thinking: ThinkingPolicy
        ``inherit`` follows the active session. ``on`` or ``off`` overrides
        internal requests explicitly, independently of their token budgets.
        Defaults to ``inherit``. User-visible ``write`` calls are unaffected.

    """

    thinking: ThinkingPolicy = "inherit"

    def __post_init__(self) -> None:
        """Reject unsupported thinking policies.

        Raises
        ------
        ValueError
            If the policy is not ``inherit``, ``on`` or ``off``.

        """

        if not isinstance(self.thinking, str) or self.thinking not in {
            "inherit", "on", "off"
        }:
            raise ValueError("thinking must be 'inherit', 'on' or 'off'.")

    def thinking_override(self) -> bool | None:
        """Resolve the policy without inspecting the output budget.

        Returns
        -------
        bool | None
            Forced thinking state, or ``None`` to inherit the session.

        """

        return None if self.thinking == "inherit" else self.thinking == "on"


@lru_cache(maxsize=None)
def load_model_call_settings(path: Path) -> ModelCallSettings:
    """Return a tool's policy, inheriting when the tool declares none.

    Parameters
    ----------
    path: pathlib.Path
        Path to the tool-owned ``defaults.json``, which may be absent.

    Returns
    -------
    ModelCallSettings
        Validated immutable policy. Restart the application or notebook
        kernel after changing packaged defaults.

    Raises
    ------
    ValueError
        If the file is invalid, or its section ``MODEL_CALLS`` holds anything
        but a known policy under ``THINKING``.
    OSError
        If the file cannot be read.

    """

    defaults = load_tool_defaults(path) if path.exists() else {}
    if "MODEL_CALLS" not in defaults:
        return ModelCallSettings()
    tool = path.parent.name
    section = DefaultValues(
        f"{tool}.MODEL_CALLS", require_section(defaults, "MODEL_CALLS", tool),
    )
    policy = section.choice("THINKING", get_args(ThinkingPolicy))
    refuse_unread(section)
    return ModelCallSettings(policy)
