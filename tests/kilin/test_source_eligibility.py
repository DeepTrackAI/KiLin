"""Check which files count as documents, and which questions ask for papers."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.source_eligibility import (
    bibliography_lookup, document_candidate, paper_request,
)
from tests.kilin.tools._shared._support import chunk


class TestSourceEligibility(unittest.TestCase):

    def setUp(self) -> None:
        self.bib = chunk("bib", "memory Key2020", path="refs.BIB")
        self.bbl = chunk("bbl", "memory Key2020", path="refs.bbl")
        self.paper = chunk("paper", "memory findings", path="paper.pdf")

    def test_intrinsic_suffix_and_lookup_purpose(self) -> None:
        """Recognize both formats without classifying arbitrary PDFs."""

        self.assertFalse(document_candidate(self.bib.path))
        self.assertFalse(document_candidate(self.bbl.path))
        self.assertTrue(document_candidate(self.paper.path))
        self.assertTrue(bibliography_lookup("Find Key2020 in refs.BIB."))
        self.assertTrue(bibliography_lookup("List bibliography entries"))
        self.assertTrue(bibliography_lookup("Key2020", (self.bbl.path,)))
        self.assertTrue(paper_request("Which papers mention memory?"))
        self.assertTrue(paper_request("Show papers on bibliography tools"))
        self.assertFalse(paper_request('List all mentions of "papers"'))
        self.assertFalse(paper_request("Which papers are in refs.bbl?"))
        self.assertFalse(bibliography_lookup("Show refs.bib.txt"))

    def test_paper_words_inside_source_filenames(self) -> None:
        """Distinguish document names from paper-discovery requests."""

        for question in (
            "Describe manuscript.txt and supplement.txt.",
            "Compare article.tex and SI.tex.",
            "Read notes/article.tex.",
            "Explain `paper.md`.",
        ):
            with self.subTest(question=question):
                self.assertFalse(paper_request(question))
        self.assertTrue(paper_request(
            "Which papers discuss the method in article.tex?"
        ))
        self.assertTrue(bibliography_lookup("Find refs.bib entries."))


if __name__ == "__main__":
    unittest.main()
