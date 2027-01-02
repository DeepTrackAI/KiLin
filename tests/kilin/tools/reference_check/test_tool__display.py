"""Test how the reference check writes citations and judgements.

The chat reads a number in brackets as a link to its own evidence. A citing
sentence is therefore shown with raised numbers, and the model's comment
names references in words.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import re
from types import SimpleNamespace
import unittest

from kilin.tools._shared.claims import (
    VERDICT_PARTLY,
    VERDICT_SUPPORTED,
    Claim,
    Verdict,
)
from kilin.tools._shared.sentences import Sentence
from kilin.tools.reference_check._citations import STYLE_NONE, Citation
from kilin.tools.reference_check._matching import MATCH_PROBABLE
from kilin.tools.reference_check.tool import (
    _cited_for,
    _claim_block,
    _comment,
    _display,
    _judgement,
    _marked,
    _problems,
    _where,
)
from tests.kilin.tools._shared._support import chunk


def _sentence(text: str) -> Sentence:
    """Return a sentence of a paper.

    Parameters
    ----------
    text: str
        The sentence with its markers.

    Returns
    -------
    Sentence
        On line 4 of ``paper.md``.

    """

    return Sentence(Path("paper.md"), 4, text, chunk("a", text, line=4))


def _citations(sentence: Sentence, *markers) -> list[Citation]:
    """Return the citations with the given markers.

    Parameters
    ----------
    sentence: Sentence
        The citing sentence.
    *markers
        Text of each marker with the numbers that it cites.

    Returns
    -------
    list[Citation]
        In the given order.

    """

    found = []
    for text, *numbers in markers:
        start = sentence.text.index(text)
        # A numeric marker is recorded without what stands around it.
        printed = re.fullmatch(
            r"(?:Ref\. |[\[(])?(\d+(?:[, –]+\d+)*)(?:, p.*)?.?", text)
        marker = printed[1] if printed else text
        if marker.isdigit() and len(numbers) > 1:
            marker = ",".join(map(str, numbers))
        found.append(Citation(
            tuple(numbers), marker, sentence, start, start + len(text),
        ))
    return found


class TestSentences(unittest.TestCase):
    """Write a citing sentence for the reader and for the model."""

    def _shown(self, text, *markers, number=5) -> tuple[str, str]:
        """Return a sentence as shown and as the model gets it.

        Parameters
        ----------
        text: str
            The sentence.
        *markers
            As for ``_citations``.
        number: int, optional
            The reference in question. Defaults to 5.

        Returns
        -------
        tuple[str, str]
            For the reader and for the model.

        """

        sentence = _sentence(text)
        citations = _citations(sentence, *markers)
        report = SimpleNamespace(scan=SimpleNamespace(citations=citations))
        return (_display(report, sentence, number),
                _marked(sentence, citations))

    def test_kinds_of_markers(self) -> None:
        for text, markers, shown, marked in (
            ("Cells grow5,40 fast.", [("5,40", 5, 40)],
             "Cells grow**⁵,⁴⁰** fast.", "Cells grow [5,40] fast."),
            ("Cells grow567 fast.", [("567", 5, 6, 7)],
             "Cells grow**⁵,⁶,⁷** fast.", "Cells grow [5,6,7] fast."),
            ("Cells grow [5, 7–9] fast [2].",
             [("[5, 7–9]", 5, 7, 8, 9), ("[2]", 2)],
             "Cells grow **⁽⁵,⁷⁻⁹⁾** fast ⁽²⁾.",
             "Cells grow [5, 7–9] fast [2]."),
            ("Cells grow [5, 7, p. 12] fast.", [("[5, 7, p. 12]", 5, 7)],
             "Cells grow **⁽⁵,⁷, p. 12⁾** fast.",
             "Cells grow [5, 7, p. 12] fast."),
            ("Cells grow (5) fast.", [("(5)", 5)],
             "Cells grow **⁽⁵⁾** fast.", "Cells grow [5] fast."),
            ("As Ref. 5 shows, cells grow.", [("Ref. 5", 5)],
             "As **Ref. 5** shows, cells grow.",
             "As Ref. 5 shows, cells grow."),
            ("The mem- brane [12] grows.", [],
             "The membrane ⁽¹²⁾ grows.", "The membrane [12] grows."),
        ):
            with self.subTest(text=text):
                self.assertEqual(self._shown(text, *markers),
                                 (shown, marked))

    def test_markers_of_authors_and_years(self) -> None:
        sentence = _sentence("Cells grow (Berg, 2020) fast.")
        citation, = _citations(sentence, ("(Berg, 2020)", 5))
        report = SimpleNamespace(scan=SimpleNamespace(citations=[citation]))
        self.assertEqual(_display(report, sentence, 5),
                         "Cells grow **(Berg, 2020)** fast.")
        self.assertEqual(_marked(sentence, [citation]),
                         "Cells grow (Berg, 2020) [5] fast.")

    def test_long_sentence_is_cut_around_the_marker(self) -> None:
        start, end = "alpha " * 100, " omega" * 100
        shown, _ = self._shown(f"{start}here [5] there [2]{end}",
                               ("[5]", 5), ("[2]", 2))
        self.assertTrue(shown.startswith("… alpha "))
        self.assertTrue(shown.endswith(" omega …"))
        self.assertIn("here **⁽⁵⁾** there ⁽²⁾ omega", shown)
        self.assertLess(len(shown), 340)
        shown, _ = self._shown(f"{start}here [5].", ("[5]", 5), number=9)
        self.assertTrue(shown.startswith("alpha alpha"))
        self.assertNotIn("here", shown)

    def test_words_that_a_work_is_cited_for(self) -> None:
        sentence = _sentence(
            "We track cells using filters [1], a fast method [2]; we "
            "count them, sort them and store them [3, 4]."
        )
        citations = _citations(sentence, ("[1]", 1), ("[2]", 2),
                               ("[3, 4]", 3, 4))
        for number, words in (
            (1, "filters"), (2, "a fast method"), (9, ""),
            (4, "we count them, sort them and store them"),
        ):
            with self.subTest(number=number):
                self.assertEqual(_cited_for(sentence, citations, number),
                                 words)

    def test_places(self) -> None:
        sentence = _sentence("Text")
        self.assertEqual(_where(sentence), "line 4")
        page = replace(sentence.chunk, section="Page 3")
        self.assertEqual(_where(replace(sentence, chunk=page)),
                         "Page 3, line 4")


class TestJudgements(unittest.TestCase):
    """Write what a cited paper says about a sentence."""

    def setUp(self) -> None:
        sentence = _sentence("Cells grow [5] fast.")
        self.report = SimpleNamespace(
            paper=Path("paper.md"), scan=SimpleNamespace(
                citations=_citations(sentence, ("[5]", 5))
            ),
        )
        passage = replace(
            chunk("b", "One.\nCells do grow.", path="berg.pdf", line=7),
            section="Page 2",
        )
        self.verdict = Verdict(
            Claim(5, sentence, Path("berg.pdf"), before="Before.",
                  after="After."),
            VERDICT_PARTLY, "Cells do grow.", passage,
            "As [5] and [6, 8] say.", (passage,), "exact",
        )

    def test_comment_names_references_in_words(self) -> None:
        self.assertEqual(_comment("As [5] and [6, 8–9] say [x]."),
                         "As ref. 5 and refs. 6,8–9 say [x].")

    def test_reference_section(self) -> None:
        line, _, quote = _judgement(self.verdict)
        self.assertTrue(line.startswith("**Verdict:** partly supported"))
        self.assertTrue(line.endswith("— As ref. 5 and refs. 6,8 say."))
        self.assertIn("“Cells do grow.” (berg.pdf, Page 2, lines 8-8)",
                      quote)
        line, = _judgement(replace(
            self.verdict, verdict=VERDICT_SUPPORTED, quote="", comment="",
            quote_chunk=None, evidence_status="missing",
        ))
        self.assertIn("to check", line)

    def test_problems_of_the_citations(self) -> None:
        scan = SimpleNamespace(
            style="brackets", uncited=[2, 9], beyond_list=[12],
            unresolved=["Berg 2020", "Ek 2021"],
            unsure=["The Ice Office 2018"], ambiguous=[("Smith 2019", (3, 4))],
        )
        report = SimpleNamespace(
            entries=[SimpleNamespace(number=n) for n in range(1, 5)],
            scan=scan,
        )
        uncited, beyond, missing, unsure, unclear = _problems(report)
        self.assertIn("2", uncited)
        self.assertNotIn("9", uncited)
        self.assertIn("12", beyond)
        self.assertEqual(missing, "- Cited but not in the reference list: "
                         "Berg 2020; Ek 2021")
        self.assertEqual(unsure, "- These look like citations too, but are "
                         "not in the reference list: The Ice Office 2018")
        self.assertIn("Smith 2019", unclear)
        self.assertIn("3, 4", unclear)
        scan.style = STYLE_NONE
        self.assertEqual(_problems(report), [])

    def test_block_in_the_list(self) -> None:
        block = "\n".join(_claim_block(self.report, 1, self.verdict, 3))
        self.assertIn("`berg.pdf`", block)
        self.assertIn("> Cells grow **⁽⁵⁾** fast.\n> — paper.md, line 4",
                      block)
        self.assertIn("“Cells do grow.” [3]", block)
        self.assertNotIn("Before.", block)
        block = "\n".join(_claim_block(
            self.report, 1, self.verdict, None, show_context=True
        ))
        self.assertIn("> Before.", block)
        self.assertIn("> After.", block)
        self.assertTrue(block.endswith("“Cells do grow.”"))

    def test_text_of_a_supplement(self) -> None:
        extra = replace(self.verdict.quote_chunk, path=Path("extra.pdf"))
        verdict = replace(
            self.verdict, quote_chunk=extra,
            claim=replace(self.verdict.claim, match_status=MATCH_PROBABLE),
        )
        self.assertIn(
            "extra.pdf", _claim_block(self.report, 1, verdict, None)[-1]
        )
        line, _, quote = _judgement(verdict)
        self.assertNotEqual(line, _judgement(self.verdict)[0])
        self.assertIn("(extra.pdf, Page 2", quote)


if __name__ == "__main__":
    unittest.main()
