"""Validate the defaults owned by the reference_check tool.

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

- ``REFERENCE_LAYOUT``, ``MATCH_RULES`` and ``CITATION_RULES``

    The values of ``REFERENCES``, ``MATCHING`` and ``CITATIONS``, as the
    reader of the reference list, the comparison of its entries with the
    files, and the search for citations take them.

- The other names

    Values of ``ESTIMATES``: how long the plan expects the work to take.

Examples
--------
>>> from kilin.tools.reference_check import _configuration
>>> _configuration.JUDGE_REPLY_TOKENS > 0
True

"""

from __future__ import annotations

from typing import Final

from kilin.tools import CONFIRMATION_CHOICES, check_source_ids
from kilin.tools._defaults import read_sections, refuse_unread
from kilin.tools._shared.references import ReferenceLayout
from ._citations import CitationRules
from ._matching import MatchRules

__all__ = [
    "CALL_SECONDS", "CITATION_RULES", "DEFAULT_CANDIDATE_ROLES",
    "DEFAULT_CONFIRMATION", "DEFAULT_EVIDENCE_ROLES", "DEFAULT_FOCUS_CLAIMS",
    "DEFAULT_LARGE_BATCHES", "DEFAULT_LOOKUP_ROLES",
    "DEFAULT_MAX_CHECKED_CLAIMS", "DEFAULT_MAX_LISTED", "DEFAULT_MAX_ONLINE",
    "DEFAULT_ONLINE_LOOKUP", "DEFAULT_PASSAGES", "DEFAULT_PASSAGE_TOKENS",
    "DEFAULT_QUICK_CLAIMS", "DEFAULT_RELATED_EVIDENCE",
    "DEFAULT_RELATED_LOOKUP", "DEFAULT_RETRY_PASSAGES", "DEFAULT_TARGET_ROLES",
    "DEFAULT_VERIFY", "JUDGE_REPLY_TOKENS", "MATCH_RULES",
    "PROMPT_OVERHEAD_TOKENS", "PROMPT_TOKENS_PER_SECOND", "REFERENCE_LAYOUT",
    "REPLY_SHARE", "REPLY_TOKENS_PER_SECOND",
]

_settings, _estimates, _references, _matching, _citations = read_sections(
    __file__, "SETTINGS", "ESTIMATES", "REFERENCES", "MATCHING", "CITATIONS"
)

DEFAULT_TARGET_ROLES: Final = _settings.checked(
    "TARGET_ROLES", check_source_ids
)
DEFAULT_CANDIDATE_ROLES: Final = _settings.checked(
    "CANDIDATE_ROLES", check_source_ids
)
DEFAULT_EVIDENCE_ROLES: Final = _settings.checked(
    "EVIDENCE_ROLES", check_source_ids
)
DEFAULT_LOOKUP_ROLES: Final = _settings.checked(
    "LOOKUP_ROLES", check_source_ids
)
DEFAULT_RELATED_EVIDENCE: Final = _settings.checked(
    "RELATED_EVIDENCE", check_source_ids
)
DEFAULT_RELATED_LOOKUP: Final = _settings.checked(
    "RELATED_LOOKUP", check_source_ids
)
DEFAULT_MAX_LISTED: Final = _settings.integer("MAX_LISTED", 1, 1000)
DEFAULT_VERIFY: Final = _settings.flag("VERIFY")
DEFAULT_PASSAGES: Final = _settings.integer("PASSAGES", 1, 20)
DEFAULT_PASSAGE_TOKENS: Final = _settings.integer("PASSAGE_TOKENS", 300, 16000)
DEFAULT_RETRY_PASSAGES: Final = _settings.integer("RETRY_PASSAGES", 0, 20)
DEFAULT_FOCUS_CLAIMS: Final = _settings.flag("FOCUS_CLAIMS")
DEFAULT_MAX_CHECKED_CLAIMS: Final = _settings.integer(
    "MAX_CHECKED_CLAIMS", 1, 1000
)
DEFAULT_QUICK_CLAIMS: Final = _settings.integer("QUICK_CLAIMS", 1, 100)
DEFAULT_CONFIRMATION: Final = _settings.choice(
    "CONFIRMATION", CONFIRMATION_CHOICES
)
DEFAULT_LARGE_BATCHES: Final = _settings.integer("LARGE_BATCHES", 0, 1000)
DEFAULT_ONLINE_LOOKUP: Final = _settings.flag("ONLINE_LOOKUP")
DEFAULT_MAX_ONLINE: Final = _settings.integer("MAX_ONLINE", 1, 1000)

JUDGE_REPLY_TOKENS: Final = _estimates.integer("JUDGE_REPLY_TOKENS", 1, 131072)
PROMPT_TOKENS_PER_SECOND: Final = _estimates.number(
    "PROMPT_TOKENS_PER_SECOND", 0.001, 1e9
)
REPLY_TOKENS_PER_SECOND: Final = _estimates.number(
    "REPLY_TOKENS_PER_SECOND", 0.001, 1e9
)
CALL_SECONDS: Final = _estimates.number("CALL_SECONDS", 0, 1e9)
PROMPT_OVERHEAD_TOKENS: Final = _estimates.integer(
    "PROMPT_OVERHEAD_TOKENS", 0, 100000
)
REPLY_SHARE: Final = _estimates.number("REPLY_SHARE", 0, 1)

REFERENCE_LAYOUT: Final = ReferenceLayout(
    max_characters=_references.integer("REFERENCE_CHARACTERS", 1, 1000000),
    numbered_entries_min=_references.integer("NUMBERED_ENTRIES_MIN", 1, 1000),
    running_line_repeats=_references.integer("RUNNING_LINE_REPEATS", 1, 1000),
    running_line_words=_references.integer("RUNNING_LINE_WORDS", 1, 1000),
    entry_min_words=_references.integer("ENTRY_MIN_WORDS", 1, 1000),
)

MATCH_RULES: Final = MatchRules(
    first_characters=_matching.integer("FIRST_CHARACTERS", 100, 100000),
    title_words_min=_matching.integer("TITLE_WORDS_MIN", 1, 100),
    title_on_page=_matching.number("TITLE_ON_PAGE", 0, 1),
    title_found=_matching.number("TITLE_FOUND", 0, 1),
    title_probable=_matching.number("TITLE_PROBABLE", 0, 1),
    page_found=_matching.number("PAGE_FOUND", 0, 1),
    page_probable=_matching.number("PAGE_PROBABLE", 0, 1),
    entry_words_min=_matching.integer("ENTRY_WORDS_MIN", 1, 100),
    common_words=frozenset(_matching.words("COMMON_WORDS")),
)
if MATCH_RULES.title_probable > MATCH_RULES.title_found:
    raise ValueError("MATCHING.TITLE_PROBABLE must not exceed TITLE_FOUND.")
if MATCH_RULES.page_probable > MATCH_RULES.page_found:
    raise ValueError("MATCHING.PAGE_PROBABLE must not exceed PAGE_FOUND.")

CITATION_RULES: Final = CitationRules(
    bracket_markers_min=_citations.integer("BRACKET_MARKERS_MIN", 1, 1000),
    superscript_ratio=_citations.number("SUPERSCRIPT_RATIO", 0.1, 1),
    signature_characters=_citations.integer("SIGNATURE_CHARACTERS", 3, 100),
    max_range=_citations.integer("MAX_RANGE", 1, 1000),
    unit_words=frozenset(_citations.words("UNIT_WORDS")),
    byline_share=_citations.number("BYLINE_SHARE", 0, 1),
)

refuse_unread(_settings, _estimates, _references, _matching, _citations)
