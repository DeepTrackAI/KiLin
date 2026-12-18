"""Test deterministic suitability ratings without models or network.

Verify that verdicts dominate lexical overlap, confirmed evidence
changes ratings, and invalid or unsupported judgements get no stars.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.tools._shared.claims import Claim, Support, Verdict
from kilin.tools._shared.sentences import Sentence
from kilin.tools._shared._rating import (
    SuitabilityRating,
    citation_suitability,
    quote_check,
    suitability_stars,
    unconfirmed,
)
from kilin.tools.suggest_reference.tool import chat_answer
from tests.kilin.tools._shared._support import chunk

STATEMENT = "Anomalous diffusion occurs frequently in living cells."
QUOTE = "Anomalous diffusion is frequently observed in living cells."
PASSAGE = chunk("a", QUOTE, path="cited.md")


class TestSuitabilityRating(unittest.TestCase):
    """Verdict-first, quote-aware and ordinal star scoring."""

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

    def test_supported_and_confirmed_earns_five_stars(self) -> None:
        result = citation_suitability(self._support("supported"))
        self.assertEqual(result.stars, 5)
        self.assertGreaterEqual(result.score, 85)

    def test_unchecked_quote_is_capped_below_five(self) -> None:
        # A result built without a quotation check is rated from passage
        # overlap, below the band's top. Since issue 133, a checked quote
        # that was not found gives no rating at all (tested below).
        result = citation_suitability(
            self._support("supported", quote=False)
        )
        self.assertEqual(result.stars, 4.5)
        self.assertLess(result.score, 85)

    def test_support_without_a_found_quote_is_unrated(self) -> None:
        # Issue 133: the verdict rests on the model alone.
        for verdict in ("supported", "partly supported", "background"):
            for status in ("missing", "rejected"):
                with self.subTest(verdict=verdict, status=status):
                    self.assertIsNone(citation_suitability(self._support(
                        verdict, quote=False, evidence_status=status,
                    )))

    def test_found_and_close_quotes_are_rated_alike(self) -> None:
        for verdict, stars in (
            ("supported", 5), ("partly supported", 3.5), ("background", 2),
        ):
            for status in ("exact", "approximate"):
                with self.subTest(verdict=verdict, status=status):
                    rating = citation_suitability(self._support(
                        verdict, evidence_status=status,
                    ))
                    self.assertEqual(rating.stars, stars)

    def test_only_support_without_a_found_quote_is_to_check(self) -> None:
        for verdict, status, expected in (
            ("supported", "rejected", True),
            ("supported", "missing", True),
            ("supported", "short", True),
            ("partly supported", "rejected", True),
            ("partly supported", "missing", True),
            # Background may rest on a described method, without a quote.
            ("background", "missing", False),
            ("background", "rejected", False),
            ("supported", "exact", False),
            ("supported", "approximate", False),
            ("supported", "not checked", False),
            ("not supported", "not required", False),
            # A failed generation stays failed, not support to check.
            ("failed", "missing", False),
            ("unclear", "not required", False),
        ):
            with self.subTest(verdict=verdict, status=status):
                self.assertIs(unconfirmed(self._support(
                    verdict, quote=False, evidence_status=status,
                )), expected)

    def test_quote_check_words(self) -> None:
        for status, words in (
            ("exact", "quote found"), ("approximate", "quote close"),
            ("rejected", "quote not found"), ("short", "quote too short"),
            ("missing", "no quote"), ("not required", ""), ("not checked", ""),
        ):
            with self.subTest(status=status):
                self.assertEqual(quote_check(self._support(
                    "supported", evidence_status=status,
                )), words)

    def test_partial_and_background_have_separate_bands(self) -> None:
        partial = citation_suitability(self._support("partly supported"))
        background = citation_suitability(self._support("background"))
        self.assertEqual(partial.stars, 3.5)
        self.assertEqual(background.stars, 2.0)
        self.assertGreater(partial.score, background.score)

    def test_overlap_cannot_override_support_verdict(self) -> None:
        # An unsupported paper cannot get stars even if its entire text
        # repeats the statement word for word.
        for verdict in (
            "not supported", "contradicted", "not found", "no text",
            "failed", "unclear",
        ):
            with self.subTest(verdict=verdict):
                self.assertIsNone(citation_suitability(
                    self._support(verdict)
                ))

    def test_verified_citation_uses_antecedent_for_suitability(self) -> None:
        citing = chunk(
            "c", "The results of this study were published [22].",
            path="article.md",
        )
        sentence = Sentence(
            Path("article.md"), 8, citing.text, citing
        )
        claim = Claim(
            22, sentence, Path("cited.md"),
            before=(
                "The second case study implements anomalous diffusion "
                "in living cells."
            ),
        )
        verdict = Verdict(
            claim, "supported", QUOTE, PASSAGE, "Matching study.",
            (PASSAGE,),
        )
        rating = citation_suitability(verdict)
        self.assertIsNotNone(rating)
        self.assertGreaterEqual(rating.stars, 4)
        self.assertTrue(
            suitability_stars(rating).endswith(f"({rating.score}/100)")
        )

    def test_unrated_uses_empty_stars_not_a_false_zero_score(self) -> None:
        self.assertEqual(suitability_stars(None), "☆☆☆☆☆ (unrated)")

    def test_low_text_overlap_weakens_rating_without_downgrading_verdict(
        self,
    ) -> None:
        result = citation_suitability(self._support(
            "supported", statement="Mitochondrial fission causes epilepsy."
        ))
        self.assertEqual(result.stars, 4.5)

    def test_tied_verdicts_are_ordered_by_suitability(self) -> None:
        weaker = self._support(
            "supported", statement="Mitochondrial fission causes epilepsy."
        )
        stronger = self._support("supported")
        weaker = Support(
            statement=weaker.statement, cited=Path("weak.md"),
            verdict=weaker.verdict, quote=weaker.quote,
            quote_chunk=weaker.quote_chunk, comment="",
            passages=weaker.passages,
        )
        answer, evidence = chat_answer(
            STATEMENT, [weaker, stronger]
        )
        self.assertLess(answer.index("cited.md"), answer.index("weak.md"))
        self.assertEqual(len(evidence), 2)

    def test_support_to_check_is_listed_but_not_counted(self) -> None:
        # Issue 133: a mixed batch, then a batch with nothing confirmed.
        found = self._support("supported", evidence_status="exact")
        unfound = Support(
            statement=STATEMENT, cited=Path("unfound.md"),
            verdict="partly supported", quote="", quote_chunk=None,
            comment="Its quote is not in the passages.",
            passages=(PASSAGE,), evidence_status="rejected",
        )
        answer, evidence = chat_answer(STATEMENT, [unfound, found])
        self.assertIn(
            "**1 of the 2 papers checked could be cited for it, and 1 more "
            "may be, if you check it:**", answer,
        )
        self.assertLess(answer.index("cited.md"), answer.index("**To check"))
        self.assertLess(answer.index("**To check"), answer.index("unfound"))
        self.assertIn(
            "2. **Partly supported** · `unfound.md` · quote not found · "
            "☆☆☆☆☆ (unrated)", answer,
        )
        self.assertIn("Its quote is not in the passages.", answer)
        self.assertEqual(len(evidence), 1)

        answer, evidence = chat_answer(STATEMENT, [unfound])
        self.assertIn(
            "**No paper checked is confirmed by a quotation, but 1 of the 1 "
            "may support it, if you check it:**", answer,
        )
        self.assertNotIn("**To check:**", answer)
        self.assertEqual(evidence, ())

    def test_background_is_listed_once_as_context(self) -> None:
        # A background paper is context, not a paper to cite: it is not
        # counted or numbered among them, and is listed once, with its
        # quote and comment.
        cited = self._support("supported", evidence_status="exact")
        method = chunk("m", QUOTE, path="method.md")
        background = Support(
            statement=STATEMENT, cited=Path("method.md"),
            verdict="background", quote=QUOTE, quote_chunk=method,
            comment="Source of the method.", passages=(method,),
            evidence_status="exact",
        )
        answer, evidence = chat_answer(STATEMENT, [background, cited])
        self.assertIn(
            "**1 of the 2 papers checked could be cited for it:**", answer
        )
        self.assertNotIn("2. **Background**", answer)
        self.assertEqual(answer.count("`method.md`"), 1)
        context = answer.index("**Contextual or methodological")
        self.assertLess(answer.index("1. **Supported**"), context)
        self.assertIn("- `method.md` · quote found · ★", answer)
        self.assertIn(f"  *It says:* “{QUOTE}” [2]", answer)
        self.assertIn("Source of the method.", answer)
        self.assertEqual(len(evidence), 2)
        self.assertLess(context, answer.index("*Stars and scores"))

        answer, evidence = chat_answer(STATEMENT, [background])
        self.assertIn("No direct or partial support", answer)
        self.assertIn("- `method.md` · quote found · ★", answer)
        self.assertIn("*Stars and scores", answer)
        self.assertEqual(len(evidence), 1)

    def test_formatter_prints_raw_score_not_star_fraction(self) -> None:
        for score, stars, expected in (
            (0, 0.5, "½☆☆☆☆"), (9, 0.5, "½☆☆☆☆"),
            (10, 1.0, "★☆☆☆☆"), (19, 1.0, "★☆☆☆☆"),
            (20, 1.5, "★½☆☆☆"), (29, 1.5, "★½☆☆☆"),
            (30, 2.0, "★★☆☆☆"), (39, 2.0, "★★☆☆☆"),
            (40, 2.5, "★★½☆☆"), (49, 2.5, "★★½☆☆"),
            (50, 3.0, "★★★☆☆"), (59, 3.0, "★★★☆☆"),
            (60, 3.5, "★★★½☆"), (69, 3.5, "★★★½☆"),
            (70, 4.0, "★★★★☆"), (79, 4.0, "★★★★☆"),
            (80, 4.5, "★★★★½"), (89, 4.5, "★★★★½"),
            (90, 5.0, "★★★★★"), (100, 5.0, "★★★★★"),
        ):
            with self.subTest(score=score):
                rating = SuitabilityRating(score, stars)
                self.assertEqual(
                    suitability_stars(rating), f"{expected} ({score}/100)"
                )
                self.assertEqual(len(expected), 5)
                self.assertNotIn("/5", suitability_stars(rating))
        self.assertNotIn("/100", suitability_stars(None))

    def test_no_passages_or_quote_stays_in_verdict_band(self) -> None:
        result = citation_suitability(
            self._support("partly supported", quote=False, passages=False)
        )
        self.assertEqual(result.stars, 2.5)
        self.assertGreaterEqual(result.score, 40)


if __name__ == "__main__":
    unittest.main()
