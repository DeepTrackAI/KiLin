"""Hold the kinds of source cards.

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

- ``scientific_paper``

    Whether a source is a scientific paper, and its card, in one model call.

Examples
--------
>>> from kilin.retrievals.source_cards import ScientificPaperKind
>>> ScientificPaperKind.identifier
'scientific_paper'

"""

__all__: list[str] = []
