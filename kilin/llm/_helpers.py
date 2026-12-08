"""Keep shared validation and language safeguards independent of conversations.

The language heuristics and context-size rules preserve the existing model
execution policy. Backend modules import the small helpers they need without
loading optional inference dependencies at import time.

Key Features
------------
- Preserve explicit validation and model-context lookup rules.
- Determine CJK permission from original user-authored language context.
- Build reusable vocabulary suppression and immutable template observations.

Module Structure
----------------
The private ``_check_*`` functions validate generation values. Context and
token-count helpers inspect supplied metadata or tokenizer objects. The CJK
helpers retain the existing language heuristic and vocabulary filter.
``_freeze_mapping`` copies template and result data into immutable records.

Examples
--------
>>> from kilin.llm._helpers import _configured_context_size
>>> _configured_context_size({"max_position_embeddings": 4096})
4096

"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from importlib import import_module
from math import isfinite
import re
from typing import Final

from kilin.defaults import (
    load_defaults_section,
    require_default_lowercase_words,
)

__all__ = []

# Curated Unicode 17.0 Han, kana, Hangul, and Bopomofo ranges. Deliberately
# exclude general punctuation, fullwidth Latin, and unrelated Asian scripts.
# See docs/model_management.md for the coverage and tokenizer limitations.
_CJK: Final[re.Pattern[str]] = re.compile(
    "[\u1100-\u11ff\u2e80-\u2fdf\u3041-\u3096\u3099-\u309f"
    "\u30a1-\u30fa\u30fc-\u30ff\u3105-\u312f\u3131-\u318e"
    "\u31a0-\u31bf\u31f0-\u31ff\u3400-\u4dbf\u4e00-\u9fff"
    "\ua960-\ua97f\uac00-\ud7a3\ud7b0-\ud7ff\uf900-\ufaff"
    "\uff66-\uff9f\uffa0-\uffdc\U0001aff0-\U0001afff"
    "\U0001b000-\U0001b16f\U00020000-\U0002a6df"
    "\U0002a700-\U0002ee5f\U0002f800-\U0002fa1f"
    "\U00030000-\U0003347f]"
)
_CJK_REQUEST_WORDS: Final = require_default_lowercase_words(
    load_defaults_section("CHAT"), "CJK_REQUEST_WORDS", "CHAT"
)
_CJK_LANGUAGE = (
    r"(?:" + "|".join(map(re.escape, sorted(_CJK_REQUEST_WORDS))) + r")s?"
)
_CJK_REQUEST: Final[re.Pattern[str]] = re.compile(
    r"\b(?:in|into|using)\s+(?:(?:simplified|traditional|the)\s+)*"
    + _CJK_LANGUAGE + r"\b|"
    r"\b(?:use|include|show|write|print|quote|give|provide|output)\s+"
    r"(?:(?:me|a|the|some|its|original|simplified|traditional)\s+)*"
    + _CJK_LANGUAGE + r"\b|"
    r"\b" + _CJK_LANGUAGE
    + r"\s+(?:for|translation|equivalent|characters?|spelling|version)\b|"
    r"^\s*" + _CJK_LANGUAGE + r"(?:,?\s+(?:please|only))?[.!?]?\s*$",
    re.IGNORECASE,
)
_CJK_NEGATIVE: Final[re.Pattern[str]] = re.compile(
    r"\b(?:do\s+not|don['\u2019]t|never|avoid|without|no|exclude|stop)\b"
    r"[^,.!?;\n]{0,80}\b" + _CJK_LANGUAGE + r"\b|"
    r"\b" + _CJK_LANGUAGE
    + r"(?:\s+\w+){0,3}\s+not\s+(?:needed|wanted|allowed|requested)\b",
    re.IGNORECASE,
)
# Recognize common explicit switches away from CJK without treating every
# occurrence of a language name as an instruction. This is not a parser.
_LATIN_LANGUAGE = (
    r"(?:english|french|german|spanish|italian|portuguese|swedish|"
    r"norwegian|danish|dutch|finnish|icelandic|polish|czech|turkish|"
    r"pinyin|romaji|romanized\s+\w+|latin(?:[- ]script|\s+letters)?)"
)
_NON_CJK_REQUEST: Final[re.Pattern[str]] = re.compile(
    r"\b(?:in|into|use|using)\s+(?:only\s+)?" + _LATIN_LANGUAGE
    + r"\b|\b" + _LATIN_LANGUAGE + r"\s+(?:only|please)\b",
    re.IGNORECASE,
)


def _check_bool(value: bool, label: str) -> bool:
    """Validate a Boolean setting.

    Parameters
    ----------
    value: bool
        Value to validate.
    label: str
        Setting name included in an error message.

    Returns
    -------
    bool
        Validated Boolean value.

    Raises
    ------
    ValueError
        If ``value`` is not a Boolean.

    """

    if not isinstance(value, bool):
        raise ValueError(f"{label} must be True or False.")

    return value


def _check_temperature(value: float) -> float:
    """Validate and normalize a sampling temperature.

    Parameters
    ----------
    value: float
        Numeric temperature to validate.

    Returns
    -------
    float
        Finite, nonnegative temperature converted to ``float``.

    Raises
    ------
    ValueError
        If ``value`` is Boolean, nonnumeric, negative, or nonfinite, or
        cannot be represented as a finite float.

    """

    message = "Temperature must be a finite, nonnegative number."

    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(message)

    try:
        temperature = float(value)
    except OverflowError:
        raise ValueError(message) from None

    if not isfinite(temperature) or temperature < 0:
        raise ValueError(message)

    return temperature


def _text_token_count(tokenizer: object, text: str) -> int | None:
    """Count tokens in decoded text when the tokenizer permits it.

    Parameters
    ----------
    tokenizer: object
        Tokenizer-like object that may provide an ``encode`` method.
    text: str
        Decoded generated text to tokenize.

    Returns
    -------
    int | None
        Number of encoded tokens, or ``None`` when token counting is not
        supported or fails with a handled tokenizer error.

    Notes
    -----
    This is a best-effort count of re-encoded decoded text, not necessarily the
    number of generated token IDs. Encoding is first attempted without added
    special tokens; a TypeError triggers a call without that keyword. Handled
    AttributeError, TypeError, and ValueError failures return None; other
    exceptions propagate.

    """

    encode = getattr(tokenizer, "encode", None)
    if not callable(encode):
        return None

    try:
        try:
            tokens = encode(text, add_special_tokens=False)
        except TypeError:
            tokens = encode(text)
    except (AttributeError, TypeError, ValueError):
        return None

    try:
        return len(tokens)
    except TypeError:
        return None


def _config_value(config: object, name: str) -> object:
    """Read a field from a model configuration mapping or object.

    Parameters
    ----------
    config: object
        Configuration dictionary, runtime arguments, or configuration object.
    name: str
        Field to read.

    Returns
    -------
    object
        Field value, or ``None`` when the field is absent.

    """

    if isinstance(config, Mapping):
        return config.get(name)
    return getattr(config, name, None)


def _configured_context_size(config: object) -> int | None:
    """Resolve an explicitly declared language-model context size.

    Parameters
    ----------
    config: object
        Loaded model configuration or runtime arguments.

    Returns
    -------
    int | None
        Positive non-Boolean integer context size, or ``None`` if no
        supported field contains a usable value.

    Notes
    -----
    Prefer a nested text configuration to the outer model configuration.
    Recognize common architecture-specific names, with the canonical
    ``max_position_embeddings`` field taking precedence within each config.
    Do not infer a limit from RoPE scaling, sliding attention windows, or
    tokenizer truncation metadata.

    """

    for candidate in (_config_value(config, "text_config"), config):
        for field in (
            "max_position_embeddings",
            "n_positions",
            "max_seq_len",
            "max_sequence_length",
            "seq_length",
        ):
            value = _config_value(candidate, field)
            if isinstance(value, int) and not isinstance(value, bool):
                if value > 0:
                    return value
    return None


def _check_max_new_tokens(value: int | None) -> int | None:
    """Validate an optional generation-length limit.

    Parameters
    ----------
    value: int | None
        Token limit to validate.

    Returns
    -------
    int | None
        Validated positive integer or ``None``.

    Raises
    ------
    ValueError
        If ``value`` is neither ``None`` nor a positive non-Boolean integer.

    """

    if value is not None and (type(value) is not int or value < 1):
        raise ValueError("max_new_tokens must be a positive integer or None.")

    return value


def _allows_cjk(user_messages: Sequence[str]) -> bool:
    """Resolve best-effort CJK permission from user-authored text only.

    Parameters
    ----------
    user_messages: Sequence[str]
        Original user messages in chronological order. Retrieved material,
        system instructions, and assistant output must not be included.

    Returns
    -------
    bool
        Whether CJK output was authorized. Later explicit directives
        supersede earlier ones. A negative or non-CJK directive overrides
        script characters quoted in the same message; an affirmative CJK
        directive after it can explicitly reauthorize output.

    Notes
    -----
    Ordinary mentions of a language are not requests to use its script.
    This deterministic English-directive heuristic is not a general natural
    language interpreter. Unspecified follow-ups retain the latest user
    decision, including authorization from actual script use.

    """

    allowed = False
    for text in user_messages:
        negative = list(_CJK_NEGATIVE.finditer(text))
        decisions = [(match.end(), False) for match in negative]
        decisions.extend(
            (match.end(), False) for match in _NON_CJK_REQUEST.finditer(text)
        )
        decisions.extend(
            (match.end(), True)
            for match in _CJK_REQUEST.finditer(text)
            if not any(
                item.start() <= match.start() < item.end()
                for item in negative
            )
        )
        if decisions:
            # On an exact tie the restrictive directive wins.
            allowed = max(decisions, key=lambda item: (item[0], not item[1]))[
                1
            ]
        elif _CJK.search(text):
            allowed = True
    return allowed


def _cjk_token_ids(tokenizer: object) -> tuple[int, ...]:
    """Find vocabulary tokens that contain Chinese, Japanese, or Korean text.

    Parameters
    ----------
    tokenizer: object
        Loaded tokenizer with ``get_vocab`` and ``decode``.

    Returns
    -------
    tuple[int, ...]
        Sorted token IDs whose decoded text contains such a character, or
        an empty tuple when the vocabulary is unavailable.

    """

    get_vocab = getattr(tokenizer, "get_vocab", None)
    vocabulary = get_vocab() if callable(get_vocab) else None
    if not isinstance(vocabulary, dict):
        return ()
    decode = getattr(tokenizer, "decode", None)
    if not callable(decode):
        return ()
    special = getattr(tokenizer, "all_special_ids", ())
    special = (
        set(special) if isinstance(special, (list, tuple, set)) else set()
    )
    token_ids = {
        value for value in vocabulary.values()
        if type(value) is int and value >= 0 and value not in special
    }
    found = []
    for token_id in sorted(token_ids):
        text = decode([token_id])
        if isinstance(text, str) and _CJK.search(text):
            found.append(token_id)
    return tuple(found)


def _mlx_token_blocker(
    token_ids: tuple[int, ...],
) -> Callable[[object, object], object]:
    """Return an MLX logits processor that blocks the given tokens.

    Parameters
    ----------
    token_ids: tuple[int, ...]
        Token IDs that must not be generated.

    Returns
    -------
    Callable[[object, object], object]
        Processor taking the tokens so far and the next-token logits, and
        returning the logits with the blocked tokens set to minus infinity.

    """

    mx = import_module("mlx.core")
    numpy = import_module("numpy")
    penalties: dict[tuple[int, str], object] = {}

    def block(tokens: object, logits: object) -> object:
        """Set the logits of blocked tokens to minus infinity.

        Parameters
        ----------
        tokens: object
            Tokens generated so far (unused).
        logits: object
            Next-token logits of shape ``(..., vocabulary)``.

        Returns
        -------
        object
            Logits with the blocked tokens excluded.

        """

        size = int(logits.shape[-1])  # type: ignore[attr-defined]
        dtype = logits.dtype  # type: ignore[attr-defined]
        key = (size, str(dtype))
        if key not in penalties:
            penalty = numpy.zeros(size, dtype=numpy.float32)
            inside = [token for token in token_ids if 0 <= token < size]
            penalty[inside] = -numpy.inf
            penalties[key] = mx.array(penalty, dtype=dtype)
        return logits + penalties[key]  # type: ignore[operator]

    return block


def _freeze_mapping(values: Mapping[str, object]) -> tuple:
    """Copy template controls into recursively immutable value records.

    Parameters
    ----------
    values: Mapping[str, object]
        Template arguments to retain in generation results.

    Returns
    -------
    tuple
        Sorted name/value records containing immutable scalar or tuple values.

    Raises
    ------
    ValueError
        If keys or values cannot be represented as supported value records.

    """

    def freeze(value: object) -> object:
        """Copy an individual argument without retaining caller containers.

        Parameters
        ----------
        value: object
            Template argument value.

        Returns
        -------
        object
            Immutable primitive or nested tuple.

        """

        if value is None or isinstance(value, (str, bool, int, float)):
            return value
        if isinstance(value, Mapping):
            return _freeze_mapping(value)
        if isinstance(value, (list, tuple)):
            return tuple(freeze(item) for item in value)
        raise ValueError("Template arguments must contain value data only.")

    if not all(isinstance(key, str) for key in values):
        raise ValueError("Template argument names must be strings.")
    return tuple((key, freeze(value)) for key, value in sorted(values.items()))
