"""Test how suggested papers are listed in the answer.

Check their order, papers whose quote was not found, and papers that are
only background.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.tools._shared.claims import Support
from kilin.tools.suggest_reference.tool import chat_answer
from tests.kilin.tools._shared._rating_support import (
    PASSAGE,
    QUOTE,
    STATEMENT,
    RatingFixture,
)
from tests.kilin.tools._shared._support import chunk


class TestAnswer(RatingFixture):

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
        # Papers with and without a quote, then only papers without one.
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
            "**The paper checked may support it, but no quotation confirms "
            "this. Please check it:**", answer,
        )
        self.assertNotIn("**To check:**", answer)
        self.assertEqual(evidence, ())
        self.assertIn("**The paper checked could be cited for it:**",
                      chat_answer(STATEMENT, [found])[0])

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


if __name__ == "__main__":
    unittest.main()
