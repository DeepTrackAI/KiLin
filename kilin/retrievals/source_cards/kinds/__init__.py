"""Expose trusted, opt-in kinds of provenance-linked source cards.

KíLín has one kind, for scientific papers. A kind owns its instructions and
its schema; the index is the same for every kind.

Key Features
------------

- **Explicit paper support**

    The scientific-paper kind is registered in the trusted core registry.

- **Kind-owned generation**

    Select excerpts, build prompts and validate cards outside of the index.

Module Structure
----------------

- ``ScientificPaperKind``

    Source-card kind for papers, with its validation.

- ``generate_card``

    Single-call scientific-paper eligibility and summary generation.

Examples
--------
>>> from kilin.retrievals.source_cards.kinds import ScientificPaperKind
>>> ScientificPaperKind.identifier
'scientific_paper'

"""

from .scientific_paper import (
    ScientificPaperKind,
    card_passages,
    card_prompt,
    generate_card,
    parse_card,
)

__all__ = [
    "ScientificPaperKind",
    "card_passages",
    "card_prompt",
    "generate_card",
    "parse_card",
]
