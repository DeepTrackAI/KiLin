"""Define and resolve the managed native sampling parameters.

Only supported native parameters participate in this policy. Backend defaults
and explicit model recommendations remain distinct from user overrides. No
backend, GUI, model weights, or network access is needed here.

Key Features
------------
- Keep the defaults of each backend as the backend itself has them.
- Validate sparse overrides, including inactive values.
- Identify the parameters actually active for token selection.

Module Structure
----------------
``definitions`` describes native capabilities, and ``defaults`` gives their
values. ``normalize`` validates one sparse mapping. ``model_defaults`` accepts
native recommendations with explicit diagnostics. ``active_sampling``
identifies nonneutral controls.

Examples
--------
>>> from kilin.llm._sampling import normalize
>>> normalize({"top_p": 0.9}, "mlx")
{'top_p': 0.9}

"""

from __future__ import annotations

from collections.abc import Mapping
from math import isfinite

__all__ = []

# Store native defaults, not a common approximation of backend semantics.
# A neutral MLX repetition factor of 1 omits the native processor entirely.
_DESCRIPTIONS = {
    "top_p": "Cumulative probability filter (nucleus sampling).",
    "top_k": "Keep the k highest probability tokens; zero disables filtering.",
    "min_p": "Minimum probability relative to the most probable token.",
    "repetition_penalty": "Sign-aware multiplicative repetition factor.",
    "presence_penalty": "Subtract a logit penalty once per repeated token.",
    "frequency_penalty": "Subtract a penalty per occurrence of each token.",
    "repetition_context_size": "Recent tokens considered for repetition.",
    "presence_context_size": "Recent tokens considered for presence.",
    "frequency_context_size": "Recent tokens considered for frequency.",
    "seed": (
        "Random seed of a call. Set for a project's model, every turn starts "
        "from it; None uses a calculated seed there and ordinary randomness "
        "elsewhere."
    ),
}
_DEFAULTS = {
    "mlx": {
        "top_p": 0.0, "top_k": 0, "min_p": 0.0,
        "repetition_penalty": 1.0, "repetition_context_size": 20,
        "presence_penalty": 0.0, "presence_context_size": 20,
        "frequency_penalty": 0.0, "frequency_context_size": 20,
        "seed": None,
    },
    "torch": {
        "top_p": 1.0, "top_k": 50, "min_p": None,
        "repetition_penalty": 1.0, "seed": None,
    },
}
# Both apply to direct answers. A tool's own calls keep answer detection off
# unless a setting turns it on: see the side-call policy in ``LLM.generate``.
DETECTION_DEFAULTS = {
    "detect_repetition_thinking": True,
    "detect_repetition_answer": True,
}
NATIVE_SAMPLING_KEYS = frozenset(_DESCRIPTIONS)
SAMPLING_KEYS = NATIVE_SAMPLING_KEYS | DETECTION_DEFAULTS.keys()
FILTERS = ("top_p", "top_k", "min_p")
PENALTIES = ("repetition_penalty", "presence_penalty", "frequency_penalty")


def definitions(backend: str) -> tuple[dict[str, object], ...]:
    """Describe the backend's supported native sampling settings.

    Parameters
    ----------
    backend: str
        Selected backend, mlx or torch.

    Returns
    -------
    tuple[dict[str, object], ...]
        Independent parameter definitions with backend-specific defaults.

    """

    result = []
    for name, default in _DEFAULTS[backend].items():
        integer = name in ("seed", "top_k") or name.endswith("_size")
        minimum = 1 if name.endswith("_size") else 0
        maximum = 1 if name in ("top_p", "min_p") else None
        description = _DESCRIPTIONS[name]
        if name == "top_p":
            description += (
                " Zero and one disable filtering on MLX."
                if backend == "mlx" else " One disables filtering on Torch."
            )
        elif name == "repetition_penalty":
            description += (
                " Zero or one disables the penalty on MLX."
                if backend == "mlx" else " Positive; one disables it."
            )
        elif name in ("presence_penalty", "frequency_penalty"):
            minimum = None
        if name == "seed":
            maximum = 2**63 - 1
        result.append(dict(
            name=name, kind="integer" if integer else "number",
            default=default, description=description, minimum=minimum,
            maximum=maximum, nullable=default is None,
            group=("Sampling" if name in FILTERS else
                   "Other generation settings" if name == "seed" else
                   "Penalties"),
            minimum_exclusive=(
                name == "repetition_penalty" and backend == "torch"
            ),
        ))
    for name, default in DETECTION_DEFAULTS.items():
        description = (
            "Stop sustained repetition inside identifiable thinking."
            if name.endswith("thinking") else
            "Stop an answer that keeps repeating itself, including output "
            "whose phase cannot be established. The default covers direct "
            "answers only; an explicit value also covers tool calls."
        )
        result.append(dict(
            name=name, kind="boolean", default=default,
            description=description, group="Other generation settings",
        ))
    return tuple(result)


def defaults(backend: str) -> dict[str, object]:
    """Return a fresh copy of the managed backend defaults.

    Parameters
    ----------
    backend: str
        Selected native backend.

    Returns
    -------
    dict[str, object]
        Native values, including an unset seed.

    """

    return dict(_DEFAULTS[backend])


def normalize(
    values: Mapping[str, object], backend: str | None = None,
    *, vocabulary_size: int | None = None,
) -> dict[str, object]:
    """Validate explicit sampling values without silently clamping them.

    Parameters
    ----------
    values: Mapping[str, object]
        Sparse sampling values; omission inherits the underlying policy.
    backend: str | None, optional
        Selected backend. None checks the union of supported settings.
    vocabulary_size: int | None, optional
        Known actual model vocabulary bound for native MLX top-k.

    Returns
    -------
    dict[str, object]
        Validated normalized values in input order.

    Raises
    ------
    ValueError
        For unknown/unsupported keys, invalid types, or invalid ranges.

    """

    if not isinstance(values, Mapping):
        raise ValueError("Sampling settings must be a mapping.")
    supported = (SAMPLING_KEYS if backend is None else
                 _DEFAULTS[backend].keys() | DETECTION_DEFAULTS.keys())
    checked = {}
    for name, value in values.items():
        if name not in supported:
            raise ValueError(f"Unsupported sampling setting: {name}")
        if name in DETECTION_DEFAULTS:
            if type(value) is not bool:
                raise ValueError(f"{name} must be a bool.")
            checked[name] = value
            continue
        if value is None and (
            name == "seed" or (name == "min_p" and backend != "mlx")
        ):
            checked[name] = None
            continue
        if name in ("seed", "top_k") or name.endswith("_size"):
            minimum = 1 if name.endswith("_size") else 0
            valid = type(value) is int and value >= minimum
            if valid and name == "seed":
                valid = value <= 2**63 - 1
            if valid and name == "top_k" and backend == "mlx":
                if vocabulary_size is not None and value != 0:
                    valid = value < vocabulary_size
            if not valid:
                raise ValueError(f"Invalid integer sampling setting: {name}")
        else:
            if type(value) not in (int, float):
                raise ValueError(f"Invalid numeric sampling setting: {name}")
            try:
                value = float(value)
            except OverflowError as error:
                raise ValueError(
                    f"Nonfinite sampling setting: {name}"
                ) from error
            if not isfinite(value):
                raise ValueError(f"Nonfinite sampling setting: {name}")
            if name in ("top_p", "min_p") and not 0 <= value <= 1:
                raise ValueError(f"{name} must be between zero and one.")
            if name == "repetition_penalty" and (
                value < 0 or (backend == "torch" and value == 0)
            ):
                raise ValueError(f"Invalid sampling setting: {name}")
        checked[name] = value
    return checked


def model_defaults(
    recommendations: Mapping[str, object], backend: str,
    *, vocabulary_size: int | None = None,
) -> tuple[dict[str, object], tuple[str, ...]]:
    """Select only valid managed model-native recommendations.

    Parameters
    ----------
    recommendations: Mapping[str, object]
        Native generation metadata from the loaded model revision.
    backend: str
        Selected execution backend.
    vocabulary_size: int | None, optional
        Known model vocabulary bound for MLX top-k.

    Returns
    -------
    tuple[dict[str, object], tuple[str, ...]]
        Accepted recommendations and diagnostics for rejected fields.

    Notes
    -----
    Native null values are omitted recommendations, not explicit overrides.
    Seed, temperature, thinking, and output budget are never imported.

    """

    accepted = {}
    diagnostics = []
    for name, value in recommendations.items():
        if (name not in NATIVE_SAMPLING_KEYS
                or name == "seed" or value is None):
            continue
        try:
            accepted.update(normalize(
                {name: value}, backend, vocabulary_size=vocabulary_size,
            ))
        except ValueError as error:
            diagnostics.append(f"Ignored model recommendation: {error}")
    return accepted, tuple(diagnostics)


def active_sampling(
    values: Mapping[str, object], backend: str, temperature: float,
) -> dict[str, object]:
    """Return nonneutral sampling and penalty controls active on this call.

    Parameters
    ----------
    values: Mapping[str, object]
        Fully resolved backend-native values.
    backend: str
        Selected backend, mlx or torch.
    temperature: float
        Resolved native temperature; zero disables stochastic filters.

    Returns
    -------
    dict[str, object]
        Active parameter values, excluding neutral and inactive controls.

    """

    active = {}
    if temperature > 0:
        top_p = values["top_p"]
        if top_p != 1 and (backend != "mlx" or top_p != 0):
            active["top_p"] = top_p
        for name in ("top_k", "min_p", "seed"):
            value = values[name]
            if value is not None and (name == "seed" or value != 0):
                active[name] = value
    for name in PENALTIES:
        value = values.get(name)
        neutral = (None, 0, 1) if name == "repetition_penalty" else (None, 0)
        if value not in neutral:
            active[name] = value
            context = name.replace("_penalty", "_context_size")
            if context in values:
                active[context] = values[context]
    return active
