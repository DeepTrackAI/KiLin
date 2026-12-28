"""Test which earlier evidence a follow-up works on, and how it is cited."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.sources._extraction import PdfPageExtraction
from kilin.tools import EarlierTurn
from kilin.tools._shared.earlier_turns import newest_listed, saved_passage

PAPER = Path("folder/paper.pdf")


def turn(number, texts=("Text.",), *, linked=True):
    """Return an earlier turn with the texts as its evidence."""
    return EarlierTurn(number, "Question", (PAPER,) * len(texts), texts,
                       linked=linked)


class TestNewestListed(unittest.TestCase):

    def test_newest_related_turn_with_evidence(self):
        for turns, expected in (
            ([turn(3), turn(2)], 3),
            ([turn(3, ()), turn(2)], 2),
            ([turn(3, linked=False), turn(2)], 2),
            ([turn(3, linked=False), turn(2, linked=False)], 3),
            ([turn(3, linked=False), turn(2, ())], 3),
        ):
            with self.subTest(turns=turns):
                self.assertEqual(newest_listed(turns).number, expected)

    def test_no_evidence(self):
        self.assertIsNone(newest_listed([]))
        self.assertIsNone(newest_listed([turn(1, ())]))


class TestSavedPassage(unittest.TestCase):

    def test_everything_that_was_saved_is_kept(self):
        extraction = PdfPageExtraction(page=4, method="native")
        saved = saved_passage(EarlierTurn(
            1, "Question", (Path("other.md"), PAPER), ("Other.", "Text."),
            (1, 12), pages=(None, 4), cells=(None, None), end_lines=(2, 15),
            kinds=("markdown", "pdf_page"), sections=(None, "Results"),
            symbols=(None, "run"), pdf_extractions=(None, extraction),
        ), 1)
        self.assertEqual(saved.evidence(3), {
            "citation": 3, "path": PAPER, "start_line": 12, "end_line": 15,
            "symbol": "run", "text": "Text.", "cell": None, "page": 4,
            "kind": "pdf_page", "section": "Results",
            "pdf_extraction": extraction,
        })
        self.assertIn("paper.pdf", saved.location())
        self.assertNotIn("folder", saved.location())
        self.assertIn("4", saved.location())

    def test_missing_places_are_left_out(self):
        saved = saved_passage(turn(1, ("One\ntwo\nthree",)), 0)
        self.assertEqual(saved.start_line, 0)
        self.assertEqual(saved.evidence(1), {
            "citation": 1, "path": PAPER, "start_line": 1, "end_line": 3,
            "symbol": None, "text": "One\ntwo\nthree", "cell": None,
        })
        self.assertEqual(saved.location(),
                         "paper.pdf | Page unknown | Lines 1-3")

    def test_last_line_follows_from_the_text(self):
        for text, last in (("", 7), ("One", 7), ("One\ntwo", 8)):
            with self.subTest(text=text):
                saved = saved_passage(EarlierTurn(
                    1, "Question", (PAPER,), (text,), (7,),
                ), 0)
                self.assertEqual((saved.start_line, saved.end_line),
                                 (7, last))


if __name__ == "__main__":
    unittest.main()
