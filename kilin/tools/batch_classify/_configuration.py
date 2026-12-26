"""Validate the defaults owned by the batch_classify tool.

Key Features
------------

- **Settings and internal values**

    A project type can change the values of ``SETTINGS``; the others belong
    to the tool.

- **Checked at import**

    A missing or unknown name, a wrong type and a value out of range are
    refused when the tool is imported.

Module Structure
----------------

- ``DEFAULT_...``

    Values of ``SETTINGS``.

- ``check_categories``

    The check of a list of categories, also used for the setting of a
    project type.

- The other names

    Values of ``ESTIMATES``: how long the plan expects the work to take,
    and how many missing labels are asked for together.

Examples
--------
>>> from kilin.tools.batch_classify import _configuration
>>> _configuration.DEFAULT_BATCH_TOKENS > 0
True

"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Final

from kilin.tools import CONFIRMATION_CHOICES
from kilin.tools._defaults import read_sections, refuse_unread

__all__ = [
    "DEFAULT_BATCH_TOKENS", "DEFAULT_CASE_SENSITIVE", "DEFAULT_CATEGORIES",
    "DEFAULT_CONFIRMATION", "DEFAULT_CONTEXT_LINES", "DEFAULT_LARGE_BATCHES",
    "DEFAULT_MAX_LISTED", "DEFAULT_MAX_MODEL_CALLS", "DEFAULT_WHOLE_WORDS",
    "PROMPT_OVERHEAD_TOKENS", "PROMPT_TOKENS_PER_SECOND",
    "REPLY_TOKENS_PER_ITEM", "REPLY_TOKENS_PER_SECOND", "RETRY_GROUP",
    "check_categories",
]


def check_categories(
    where: str, data: Mapping[str, object], name: str,
    default: tuple[str, ...] = (),
) -> tuple[str, ...]:
    """Return the categories of a setting, or its default.

    Parameters
    ----------
    where: str
        Location for the error.
    data: Mapping[str, object]
        The settings.
    name: str
        Setting name.
    default: tuple[str, ...], optional
        Value when the setting is absent. Defaults to ``()``.

    Returns
    -------
    tuple[str, ...]
        The labels without surrounding spaces; ``()`` lets the tool choose
        them from the question.

    Raises
    ------
    ValueError
        If the setting is not an empty list or 2-8 distinct labels of at
        most 40 characters.

    """

    if name not in data:
        return default
    labels = data[name]
    if (
        not isinstance(labels, list)
        or len(labels) == 1
        or len(labels) > 8
        or not all(
            isinstance(label, str) and 0 < len(label.strip()) <= 40
            for label in labels
        )
        or len({label.strip().casefold() for label in labels}) < len(labels)
    ):
        raise ValueError(
            f"{where!r} {name} must be 2-8 distinct labels of at most 40 "
            "characters, or empty."
        )
    return tuple(label.strip() for label in labels)


_settings, _estimates = read_sections(__file__, "SETTINGS", "ESTIMATES")

DEFAULT_CASE_SENSITIVE: Final = _settings.flag("CASE_SENSITIVE")
DEFAULT_WHOLE_WORDS: Final = _settings.flag("WHOLE_WORDS")
DEFAULT_CONTEXT_LINES: Final = _settings.integer("CONTEXT_LINES", 0, 5)
DEFAULT_MAX_LISTED: Final = _settings.integer("MAX_LISTED", 1, 1000)
DEFAULT_CATEGORIES: Final = _settings.checked("CATEGORIES", check_categories)
DEFAULT_BATCH_TOKENS: Final = _settings.integer("BATCH_TOKENS", 500, 8000)
DEFAULT_MAX_MODEL_CALLS: Final = _settings.integer("MAX_MODEL_CALLS", 1, 200)
DEFAULT_CONFIRMATION: Final = _settings.choice(
    "CONFIRMATION", CONFIRMATION_CHOICES
)
DEFAULT_LARGE_BATCHES: Final = _settings.integer("LARGE_BATCHES", 0, 100)

PROMPT_TOKENS_PER_SECOND: Final = _estimates.number(
    "PROMPT_TOKENS_PER_SECOND", 0.001, 1e9
)
REPLY_TOKENS_PER_SECOND: Final = _estimates.number(
    "REPLY_TOKENS_PER_SECOND", 0.001, 1e9
)
REPLY_TOKENS_PER_ITEM: Final = _estimates.integer(
    "REPLY_TOKENS_PER_ITEM", 0, 100000
)
PROMPT_OVERHEAD_TOKENS: Final = _estimates.integer(
    "PROMPT_OVERHEAD_TOKENS", 0, 100000
)
RETRY_GROUP: Final = _estimates.integer("RETRY_GROUP", 1, 10000)

refuse_unread(_settings, _estimates)
