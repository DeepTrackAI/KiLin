"""Prepare judgements of a paper for ratings and answers.

The tests of the ratings and those of the answers that show them use the
same statement, quote and passage.

"""

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.tools._shared.claims import Support
from tests.kilin.tools._shared._support import chunk

STATEMENT = "Anomalous diffusion occurs frequently in living cells."
QUOTE = "Anomalous diffusion is frequently observed in living cells."
PASSAGE = chunk("a", QUOTE, path="cited.md")


class RatingFixture(unittest.TestCase):
    """Build a judgement with or without its quote and passages."""

    def _support(
        self, verdict: str, *, quote: bool = True,
        passages: bool = True, statement: str = STATEMENT,
        evidence_status: str = "not checked",
    ) -> Support:
        return Support(
            statement=statement,
            cited=Path("cited.md"),
            verdict=verdict,
            quote=QUOTE if quote else "",
            quote_chunk=PASSAGE if quote else None,
            comment="",
            passages=(PASSAGE,) if passages else (),
            evidence_status=evidence_status,
        )
