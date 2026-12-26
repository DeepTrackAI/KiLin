"""Unit tests for resolving papers a question describes.

Check year and title-word matching against source-card metadata, earlier
and later papers, file-name years, and that ambiguous or generic
descriptions resolve to nothing.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.retrievals.source_descriptions import _description_mentions

CARDS = {
    Path("mijalkov17braph.pdf"): {
        "title": "BRAPH: A graph theory software for the analysis of brain "
                 "connectivity",
        "year": "2017",
    },
    Path("tiunn26braph2.pdf"): {
        "title": "BRAPH 2: A flexible, open-source, reproducible framework",
        "year": "2026",
    },
    Path("patil25deep.pdf"): {
        "title": "Deep-Learning Investigation of Vibrational Raman Spectra",
        "year": "",
    },
    Path("yao25connecting.pdf"): {
        "title": "Connecting genomic results to human brain cell types",
        "year": "2024",
    },
}


def _names(question: str, cards=CARDS) -> list[str]:
    """Return the files of the descriptions that fit one file only."""

    found = [files for *_, files in _description_mentions(question, cards)]
    return list(dict.fromkeys(
        files[0].name for files in found if len(files) == 1
    ))


class TestDescriptionMentions(unittest.TestCase):

    def test_year_and_title_words(self):
        cases = {
            "How does it compare with the 2017 paper?":
                ["mijalkov17braph.pdf"],
            "Give me an overview of the BRAPH 2 paper.":
                ["tiunn26braph2.pdf"],
            "Now tell me about the deep learning article.":
                ["patil25deep.pdf"],
            "Compare the 2017 paper with the deep learning article.":
                ["mijalkov17braph.pdf", "patil25deep.pdf"],
            "What does the study published in 2024 find?":
                ["yao25connecting.pdf"],
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(_names(question), expected)

    def test_earlier_and_later_papers(self):
        self.assertEqual(
            _names("How does BRAPH 2 differ from the earlier BRAPH "
                   "framework?"),
            ["tiunn26braph2.pdf", "mijalkov17braph.pdf"],
        )
        self.assertEqual(
            _names("How is it different from the original BRAPH software?"),
            ["mijalkov17braph.pdf"],
        )
        self.assertEqual(
            _names("Does the newer BRAPH paper support Python?"),
            ["tiunn26braph2.pdf"],
        )

    def test_authors_and_the_beginning_of_the_file_name(self):
        cards = {
            Path("a.pdf"): {
                "title": "Bleaching of dyes", "year": "2020",
                "authors": "Jane Smith1,2 and Paul de la Cruz-Rossi*",
            },
            Path("b.pdf"): {
                "title": "Optical tweezers", "year": "2021",
                "authors": "M. Lee, J. Smith & K. Berg",
            },
            Path("jones_nature.pdf"): {"title": "Water", "authors": ""},
        }
        for description, expected in (
            # Smith is also the second author of b.pdf.
            ("the Smith paper", "a.pdf"),
            ("the smith et al. article", "a.pdf"),
            ("the 2020 Smith paper", "a.pdf"),
            ("the Smith bleaching paper", "a.pdf"),
            ("the Cruz-Rossi study", "a.pdf"),
            ("the Berg paper", "b.pdf"),
            ("the Lee and Smith paper", "b.pdf"),
            ("the Lee & Smith paper", "b.pdf"),
            ("the methods of the Lee paper", "b.pdf"),
            ("the Jones manuscript", "jones_nature.pdf"),
            ("the 2021 Smith paper", "b.pdf"),
            ("the J paper", None), ("the nature paper", None),
        ):
            with self.subTest(description=description):
                self.assertEqual(
                    _names(f"Summarize {description}.", cards),
                    [expected] if expected else [])
        cards[Path("c.pdf")] = {"title": "Lenses", "authors": "A. Smith"}
        self.assertEqual(_names("Summarize the Smith paper.", cards), [])

    def test_description_ends_where_the_next_phrase_begins(self):
        for question, spans in (
            ("Write the abstract of the paper.", []),
            ("Improve the methods section of our manuscript.", []),
            ("Compare the draft with the DIVA paper.", ["the DIVA paper"]),
            ("What is the aim of this deep article?",
             ["this deep article"]),
            ("Explain the quality of life study.",
             ["the quality of life study"]),
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    [question[a:b] for a, b, _ in
                     _description_mentions(question, CARDS)], spans)

    def test_versioned_title_spelling_is_exact_and_unambiguous(self):
        for question in (
            "Summarize the BRAPH2 paper.",
            "Summarize the BRAPH 2 paper.",
            "Summarize the BRAPH-2 paper.",
        ):
            with self.subTest(question=question):
                self.assertEqual(_names(question), ["tiunn26braph2.pdf"])
        self.assertEqual(_names("Summarize the BRAPH paper."), [])
        self.assertEqual(
            _names("Compare the 2017 paper with the BRAPH2 paper."),
            ["mijalkov17braph.pdf", "tiunn26braph2.pdf"],
        )
        twins = {
            **CARDS,
            Path("another.pdf"): {"title": "BRAPH2 User Guide"},
        }
        self.assertEqual(
            _names("How does BRAPH2 compare?", twins), []
        )

    def test_year_from_the_file_name_and_unknown_years(self):
        # patil25deep has no card year: its file name says 2025.
        self.assertEqual(_names("Summarize the 2025 paper."),
                         ["patil25deep.pdf"])
        # With no year anywhere, it may be any year: nothing resolves.
        cards = {**CARDS, Path("notes.pdf"): {"title": "Lab notes"}}
        self.assertEqual(_names("Summarize the 2025 paper.", cards), [])

    def test_ambiguous_or_generic_descriptions_resolve_to_nothing(self):
        for question in (
            "Summarize the brain paper.",  # two titles say brain
            "What are the limitations of this paper?",
            "Compare it with the previous article.",
            "What did the DIVA paper use as input?",  # not in any title
            "Which paper from 2024 or 2025 studies aging?",
        ):
            with self.subTest(question=question):
                self.assertEqual(_names(question), [])

    def test_pronoun_before_a_preposition_starts_no_description(self):
        """KiLinSystemTests 070 Q8 names study_a.txt; "this" is a pronoun."""
        cards = {Path("study_a.txt"): {
            "title": "Correcting synthetic image drift with fixed "
                     "fluorescent beads",
            "year": "2026",
        }}
        question = ("Write a report of study_a.txt using the "
                    "technical_summary template. Clearly identify this as a "
                    "synthetic study.")
        self.assertEqual(_description_mentions(question, cards), [])
        self.assertEqual(
            _description_mentions("Is that a synthetic study?", cards), [],
        )
        # A determiner still starts a description.
        question = "Compare this with the 2026 study."
        self.assertEqual(
            [question[a:b] for a, b, _ in
             _description_mentions(question, cards)],
            ["the 2026 study"],
        )
        self.assertEqual(
            _names("Summarize the synthetic image drift study.", cards),
            ["study_a.txt"],
        )


if __name__ == "__main__":
    unittest.main()
