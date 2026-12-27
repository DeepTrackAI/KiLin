"""Validate the defaults owned by the generate_paper_summary tool.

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

    Values of ``SETTINGS``, and ``DEFAULT_REFERENCE_ITEMS`` of ``REFERENCES``.

- ``BEGINNING_PASSAGES``, ``BEGINNING_CHARACTERS`` and
  ``ORGANISATION_WORDS``

    Values of ``PAPER``: where the authors and the title are looked for.

- ``REFERENCE_LAYOUT`` and ``COMMON_WORDS``

    Values of ``REFERENCES``: how the reference list is read, and words that
    do not tell references apart.

- ``EARLIER_SECTION_WORDS``, ``HEADLINE_TOKENS`` and
  ``REFERENCES_TOKENS``

    Values of ``WRITING``.

- ``TEMPLATE_RULES``

    The values of ``TEMPLATE_VALIDATION``, as the check of a template and of
    a report takes them.

- The other names

    Values of ``ESTIMATES``: how long the plan expects the work to take.

Examples
--------
>>> from kilin.tools.generate_paper_summary import _configuration
>>> _configuration.BEGINNING_PASSAGES > 0
True

"""

from __future__ import annotations

from typing import Final

from kilin.tools import CONFIRMATION_CHOICES, check_source_ids
from kilin.tools._defaults import read_sections, refuse_unread
from kilin.tools._shared.planning import read_speed
from kilin.tools._shared.references import ReferenceLayout
from kilin.tools._shared.report_templates import (
    TemplateRules, check_template_name,
)

__all__ = [
    "BEGINNING_CHARACTERS", "BEGINNING_PASSAGES", "COMMON_WORDS",
    "DEFAULT_CONFIRMATION", "DEFAULT_EVIDENCE_ROLES", "DEFAULT_LARGE_BATCHES",
    "DEFAULT_MAX_MODEL_CALLS", "DEFAULT_PART_TOKENS",
    "DEFAULT_REFERENCE_ITEMS", "DEFAULT_RELATED_EVIDENCE",
    "DEFAULT_REPAIR_ATTEMPTS", "DEFAULT_TARGET_ROLES", "DEFAULT_TEMPLATE",
    "EARLIER_SECTION_WORDS", "HEADLINE_TOKENS", "NOTE_REPLY_TOKENS",
    "ORGANISATION_WORDS", "PART_PROMPT_TOKENS", "REFERENCES_REPLY_TOKENS",
    "REFERENCES_TOKENS", "REFERENCE_LAYOUT", "REPLY_SHARE",
    "SECTION_PROMPT_TOKENS", "SECTION_REPLY_TOKENS", "SPEED", "TEMPLATE_RULES",
]

(
    _settings, _paper, _references, _writing, _validation, _estimates,
) = read_sections(
    __file__, "SETTINGS", "PAPER", "REFERENCES", "WRITING",
    "TEMPLATE_VALIDATION", "ESTIMATES",
)

DEFAULT_TEMPLATE: Final = _settings.checked("TEMPLATE", check_template_name)
DEFAULT_PART_TOKENS: Final = _settings.integer("PART_TOKENS", 1000, 16000)
DEFAULT_REPAIR_ATTEMPTS: Final = _settings.integer("REPAIR_ATTEMPTS", 0, 4)
DEFAULT_MAX_MODEL_CALLS: Final = _settings.integer("MAX_MODEL_CALLS", 1, 200)
DEFAULT_CONFIRMATION: Final = _settings.choice(
    "CONFIRMATION", CONFIRMATION_CHOICES
)
DEFAULT_LARGE_BATCHES: Final = _settings.integer("LARGE_BATCHES", 0, 100)
DEFAULT_TARGET_ROLES: Final = _settings.checked(
    "TARGET_ROLES", check_source_ids
)
DEFAULT_EVIDENCE_ROLES: Final = _settings.checked(
    "EVIDENCE_ROLES", check_source_ids
)
DEFAULT_RELATED_EVIDENCE: Final = _settings.checked(
    "RELATED_EVIDENCE", check_source_ids
)

BEGINNING_PASSAGES: Final = _paper.integer("BEGINNING_PASSAGES", 1, 100)
BEGINNING_CHARACTERS: Final = _paper.integer(
    "BEGINNING_CHARACTERS", 1, 1000000
)
ORGANISATION_WORDS: Final = frozenset(_paper.words("ORGANISATION_WORDS"))

REFERENCE_LAYOUT: Final = ReferenceLayout(
    max_characters=_references.integer("REFERENCE_CHARACTERS", 1, 1000000),
    numbered_entries_min=_references.integer("NUMBERED_ENTRIES_MIN", 1, 1000),
    running_line_repeats=_references.integer("RUNNING_LINE_REPEATS", 1, 1000),
    running_line_words=_references.integer("RUNNING_LINE_WORDS", 1, 1000),
    entry_min_words=_references.integer("ENTRY_MIN_WORDS", 1, 1000),
)
# Items of a section on references that has no limit of its own.
DEFAULT_REFERENCE_ITEMS: Final = _references.bounds("DEFAULT_REFERENCE_ITEMS")
# Words that do not tell one reference from another.
COMMON_WORDS: Final = _references.words("COMMON_WORDS")

# Words of each earlier section that the model sees, so that it does not
# repeat them.
EARLIER_SECTION_WORDS: Final = _writing.integer(
    "EARLIER_SECTION_WORDS", 1, 100000
)
# Longest replies: a headline of one line, and a few reference numbers.
HEADLINE_TOKENS: Final = _writing.integer("HEADLINE_TOKENS", 1, 100000)
REFERENCES_TOKENS: Final = _writing.integer("REFERENCES_TOKENS", 1, 100000)

TEMPLATE_RULES: Final = TemplateRules(
    limit_tolerance=_validation.number("LIMIT_TOLERANCE", 0, 1),
    min_total_words=_validation.integer("MIN_TOTAL_WORDS", 1, 1000000),
)

SPEED: Final = read_speed(_estimates)
NOTE_REPLY_TOKENS: Final = _estimates.integer("NOTE_REPLY_TOKENS", 1, 131072)
SECTION_REPLY_TOKENS: Final = _estimates.integer(
    "SECTION_REPLY_TOKENS", 1, 131072
)
# Instructions around one part that is read, and around one section.
PART_PROMPT_TOKENS: Final = _estimates.integer(
    "PART_PROMPT_TOKENS", 0, 1000000
)
SECTION_PROMPT_TOKENS: Final = _estimates.integer(
    "SECTION_PROMPT_TOKENS", 0, 1000000
)
# Share of its room that a reply uses on average.
REPLY_SHARE: Final = _estimates.number("REPLY_SHARE", 0, 1)
# A reply that chooses references, such as "4, 17".
REFERENCES_REPLY_TOKENS: Final = _estimates.integer(
    "REFERENCES_REPLY_TOKENS", 0, 1000000
)

refuse_unread(
    _settings, _paper, _references, _writing, _validation, _estimates
)
