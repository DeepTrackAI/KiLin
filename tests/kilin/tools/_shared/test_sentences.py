"""Unit tests for splitting indexed text into sentences.

Check sentence boundaries, abbreviations that do not end a sentence, and
repeated sentences in overlapping passages.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.tools._shared.sentences import split_sentences
from tests.kilin.tools._shared._pdf_support import pdf_chunk
from tests.kilin.tools._shared._support import chunk


class TestSplitSentences(unittest.TestCase):
    """Split passages at sentence ends only."""

    def test_sentence_ends(self) -> None:
        sentences = split_sentences(
            [chunk("a", "Cells grow fast. They divide often! Do they stop?")],
            min_words=1,
        )
        self.assertEqual(
            [s.text for s in sentences],
            ["Cells grow fast.", "They divide often!", "Do they stop?"],
        )

    def test_abbreviations_do_not_end_sentences(self) -> None:
        text = (
            "Together with Ref. 50, these data agree (Fig. 5A). As in "
            "Eq. 3 and refs. 12,13, the fit holds [3, Thm. 2; 4, Prop. A.1; "
            "5, Lem. 7; 6, Cor. 8; 7, Def. 9; 8, Ch. 1; 9, Chap. 2]. A new "
            "sentence starts."
        )
        sentences = split_sentences([chunk("a", text)], min_words=1)
        self.assertEqual(
            [s.text for s in sentences],
            [
                "Together with Ref. 50, these data agree (Fig. 5A).",
                "As in Eq. 3 and refs. 12,13, the fit holds [3, Thm. 2; 4, "
                "Prop. A.1; 5, Lem. 7; 6, Cor. 8; 7, Def. 9; 8, Ch. 1; 9, "
                "Chap. 2].",
                "A new sentence starts.",
            ],
        )

    def test_initials_in_a_citation_do_not_end_a_sentence(self) -> None:
        """Lists have two people of the same name: "J. Abel" and "R. Abel"."""

        for text, count in (
            ("Cells grow (J. M. Abel, 2019; R. Abel & Brook, 2018) fast.", 1),
            ("Cells grow [R. Abel, 2019; J. Abel, 2018] fast.", 1),
            ("Cells need vitamin D. Abel says so.", 2),
            ("Cells grow as in panel B. They divide.", 2),
        ):
            with self.subTest(text=text):
                self.assertEqual(len(split_sentences(
                    [chunk("a", text)], min_words=1)), count)

    def test_overlapping_passages_repeat_nothing(self) -> None:
        passages = [
            chunk("a", "First sentence here now. Second sentence here now."),
            chunk("b", "Second sentence here now. Third sentence here now.",
                  line=2),
        ]
        self.assertEqual(len(split_sentences(passages)), 3)


    def test_sentence_cut_by_a_passage_boundary_is_joined(self) -> None:
        # The first passage stops inside a sentence; the second starts
        # inside it, repeating a few words (the overlap).
        passages = [
            chunk("a", "Cells grow fast. The genu and splenium link "
                       "frontal regions and occipital-"),
            chunk("b", "frontal regions and occipital- parietal cortex "
                       "across brain regions60. Next one starts here.",
                  line=2),
        ]
        self.assertEqual(
            [s.text for s in split_sentences(passages, min_words=1)],
            [
                "Cells grow fast.",
                "The genu and splenium link frontal regions and occipital- "
                "parietal cortex across brain regions60.",
                "Next one starts here.",
            ],
        )

    def test_whole_sentence_repeated_replaces_its_cut_start(self) -> None:
        passages = [
            chunk("a", "Cells grow fast. The genu and splenium link"),
            chunk("b", "The genu and splenium link frontal regions. "
                       "Next one starts here.", line=2),
        ]
        self.assertEqual(
            [s.text for s in split_sentences(passages, min_words=1)],
            [
                "Cells grow fast.",
                "The genu and splenium link frontal regions.",
                "Next one starts here.",
            ],
        )

    def test_sentence_over_three_passages(self) -> None:
        passages = [
            chunk("a", "One sentence ends. A very long sentence starts"),
            chunk("b", "sentence starts and goes on without"),
            chunk("c", "on without an end until here. Done now, all.",
                  line=3),
        ]
        sentences = split_sentences(passages, min_words=1)
        self.assertEqual(
            sentences[1].text,
            "A very long sentence starts and goes on without an end until "
            "here.",
        )
        self.assertIs(sentences[1].chunk, passages[0])

    def test_citation_at_the_top_of_the_next_passage(self) -> None:
        """It belongs to the sentence above, which has no end yet."""

        above = "Cells respond to stress, as others have shown"
        for below in (
            "(Lee, 2019).", "(see Lee et al., 2019; Wu, 2020).", "[45, 46].",
            "(7), and we agree.", "(7–9) in plants.", "& Lee (2019).",
            "(2019) in plants.", "[Lee, 2019] in plants.", "45,46 in plants.",
        ):
            for passages in (
                [chunk("a", above), chunk("b", below, line=2)],
                [chunk("a", f"{above}\n\n{below}")],
            ):
                with self.subTest(below=below, passages=len(passages)):
                    self.assertEqual(
                        [s.text for s in split_sentences(
                            passages, min_words=1)], [f"{above} {below}"])
        for below in (
            "(A) Cells in culture.", "(7) Cells in culture.", "(7)",
            "[Cells in culture.", "&c.", "(Cells of 20 plants)",
            f"(Cells {'in culture ' * 40}of 2019)",
        ):
            with self.subTest(below=below[:30]):
                self.assertEqual(
                    [s.text for s in split_sentences(
                        [chunk("a", above), chunk("b", below, line=2)],
                        min_words=1)], [above, below])

    def test_citation_that_the_end_of_a_passage_divides(self) -> None:
        above = "Cells respond to stress, as others (Ek, 2018;"
        for below, joined in (
            ("Lee, 2019) have shown.", True),
            ("Lee & Wu, 2019a, p. 3) have shown.", True),
            # Another sentence, and no year.
            ("Lee (2019) has shown it.", False),
            ("Cells of 20 plants) grow.", False),
        ):
            with self.subTest(below=below):
                self.assertEqual(
                    [s.text for s in split_sentences(
                        [chunk("a", above), chunk("b", below, line=2)],
                        min_words=1)],
                    [f"{above} {below}"] if joined else [above, below])

    def test_page_number_between_the_halves_of_a_sentence(self) -> None:
        within = [
            chunk("a", "Cells respond to stress through the\n\n– 13 –\n\n"
                       "accumulation of proteins. Next one starts.")
        ]
        across = [
            chunk("a", "Cells respond to stress through the"),
            chunk("b", "13\naccumulation of proteins. Next one starts.",
                  line=2),
        ]
        for passages in (within, across):
            with self.subTest(passages=len(passages)):
                self.assertEqual(
                    [s.text for s in split_sentences(passages, min_words=1)],
                    [
                        "Cells respond to stress through the accumulation "
                        "of proteins.",
                        "Next one starts.",
                    ],
                )

    def test_paragraphs_and_numbers_stay_apart(self) -> None:
        # A finished sentence, a heading or a capitalized start is not
        # joined across a blank line, and a lone number stays when it is
        # not between the halves of a sentence.
        passages = [
            chunk("a", "Cells grow fast.\n\n13\n\nresults follow here. "
                       "Methods\n\nWe measured cells.")
        ]
        self.assertEqual(
            [s.text for s in split_sentences(passages, min_words=1)],
            ["Cells grow fast.", "13", "results follow here.",
             "Methods", "We measured cells."],
        )

    def test_overlapping_passage_starting_earlier_is_not_joined(self) -> None:
        # The next passage starts in the overlap, before the cut sentence:
        # its lowercase start belongs to an earlier sentence.
        passages = [
            chunk("a", "Methods include (in alpha-\nbetical order): A, B and "
                       "C19–26. These methods evaluate the association of\n\n",
                  line=1),
            chunk("b", "betical order): A, B and C19–26. These methods "
                       "evaluate the association of\n\ncells with traits. "
                       "Done here.", line=2),
        ]
        texts = [s.text for s in split_sentences(passages, min_words=1)]
        self.assertEqual(
            texts,
            [
                "Methods include (in alpha- betical order): A, B and "
                "C19–26.",
                "These methods evaluate the association of cells with "
                "traits.",
                "Done here.",
            ],
        )

    def test_links_and_table_text_survive_page_reconstruction(self) -> None:
        """Ordinary document content is not classified as page furniture."""

        for meaningful in (
            "https://github.com/example/repository",
            "https://doi.org/10.1000/example",
            "Signal | Noise",
        ):
            with self.subTest(content=meaningful):
                passage = chunk(
                    "p", "We release the source at\n\n" + meaningful
                    + "\n\nand evaluated it across datasets."
                )
                sentences = split_sentences((passage,), min_words=1)
                self.assertTrue(any(
                    meaningful in sentence.text for sentence in sentences
                ))

    def test_standalone_link_between_passages_is_preserved(self) -> None:
        """A lone URL without a repeated page header remains searchable."""

        passages = (
            chunk("p1", "The paper provides data at"),
            chunk(
                "p2", "https://github.com/example/source\nand shares "
                "the results.", line=2,
            ),
        )
        texts = [
            sentence.text for sentence in split_sentences(
                passages, min_words=1
            )
        ]
        self.assertIn("https://github.com/example/source", " ".join(texts))

    def test_footers_between_the_halves_are_left_out(self) -> None:
        footer = "Nature Communications |\n\n (2025) 16:2748\n\n"
        pages = [
            chunk("a", f"Intro text here. {footer}11\n\n"),
            chunk("b", f"Article\n\nMore text here. {footer}12\n\n"),
            chunk("c", "Article\n\nSoftware ran on Numpy90 for data\n\n"
                       f"{footer}13\n\n"),
            chunk("d", "Article\n\nhttps://doi.org/10.1038/x\n\n"
                       "handling and analysis91. Next one."),
        ]
        texts = [s.text for s in split_sentences(pages, min_words=1)]
        self.assertIn(
            "Software ran on Numpy90 for data handling and analysis91.",
            texts,
        )
    def test_caption_between_the_halves_of_a_sentence(self) -> None:
        # As on pages 3 and 4 of a published paper.
        head = "I.-u. Tiunn et al.\n\nSoftwareX 35 (2026) 102791\n\n"
        pages = [
            chunk("p2", f"{head}Second page text here.\n\n"),
            chunk("p3", f"{head}The third case study builds a "
                        "distribution. The results of this study\n\n"),
            chunk("p4", f"{head}Fig. 2. Standard BRAPH 2 distribution. "
                        "a An analysis pipeline. All results can be\n"
                        "reproduced with the provided files.\n\n"
                        "were recently published [23]. Unlike the "
                        "previous examples, this case differs.",
                  line=1),
        ]
        pages = [
            pdf_chunk(page.identifier, page.text, page=number)
            for number, page in enumerate(pages, start=2)
        ]
        sentences = split_sentences(pages)
        texts = [s.text for s in sentences]
        self.assertIn(
            "The results of this study were recently published [23].",
            texts,
        )
        self.assertNotIn("were recently published [23].", texts)
        # The caption's own sentences are kept, after the joined one.
        self.assertIn(
            "All results can be reproduced with the provided files.", texts
        )
        joined = texts.index(
            "The results of this study were recently published [23]."
        )
        self.assertLess(
            joined,
            texts.index(
                "All results can be reproduced with the provided files."
            ),
        )
        self.assertEqual(sentences[joined].chunk.identifier, "p3")

    def test_caption_broken_by_a_blank_line_keeps_its_end(self) -> None:
        pages = [
            chunk("a", "Article\n\nFirst page has text. Second page "
                       "has text.\n\n"),
            chunk("b", "Article\n\nAlthough fewer in number, the\n\n"),
            chunk("c", "Article\n\nFig. 1 | Fitting the model. h Errors "
                       "in model fit, grouped\n\nby whether the model "
                       "predicts held-out scans.\n\nlong-range "
                       "connections are strong. Next sentence here.",
                  line=1),
        ]
        pages = [
            pdf_chunk(page.identifier, page.text, page=number)
            for number, page in enumerate(pages, start=1)
        ]
        texts = [s.text for s in split_sentences(pages)]
        self.assertIn(
            "Although fewer in number, the long-range connections are "
            "strong.",
            texts,
        )
        # The caption's end stays with the caption.
        self.assertTrue(any(
            "grouped by whether the model predicts held-out scans." in text
            for text in texts
        ))

    def test_figure_link_under_a_caption_is_the_caption_s(self) -> None:
        footer = "PLOS ONE | https://doi.org/10.1371/x August 1, 2017\n\n"
        pages = [
            chunk("a", f"Some text here.\n\n{footer}2 / 23\n\n"),
            chunk("b", "This atlas should contain the names and labels"
                       f"\n\n{footer}3 / 23\n\n"),
            chunk("c", "Fig 1. Overview of the software. It has layers."
                       "\n\nhttps://doi.org/10.1371/x.g001\n\n"
                       "of the brain regions as well. Next sentence here."
                       f"\n\n{footer}4 / 23\n\n",
                  line=1),
        ]
        pages = [
            pdf_chunk(page.identifier, page.text, page=number)
            for number, page in enumerate(pages, start=2)
        ]
        texts = [s.text for s in split_sentences(pages)]
        self.assertIn(
            "This atlas should contain the names and labels of the brain "
            "regions as well.",
            texts,
        )

    def test_passage_overlapping_inside_a_caption_is_not_joined(
        self,
    ) -> None:
        # The passage repeats the caption's start: the unfinished sentence
        # is the caption's own, and the text after it is not its end.
        caption = ("Supplementary Fig. 7. D-E tSNE plot of clusters. We "
                   "calculated FDR to account")
        passages = [
            chunk("a", f"Body text here.\n\n{caption}\n"),
            chunk("b", f"{caption}\nfor multiple comparison.\n\n"
                       "schizophrenia and bipolar disorder share genes. "
                       "Next sentence here."),
        ]
        passages = [
            pdf_chunk(p.identifier, p.text, page=4, line=line)
            for p, line in zip(passages, (1, 3))
        ]
        texts = [s.text for s in split_sentences(passages)]
        self.assertFalse(
            any("to account schizophrenia" in text for text in texts)
        )


if __name__ == "__main__":
    unittest.main()
