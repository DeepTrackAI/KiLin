"""Test which words of a paper a reference is judged for.

Check the sentences around a citation, and the part of a sentence that
belongs to one of its citations.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.tools._shared.sentences import Sentence, split_sentences
from kilin.tools.reference_check._citations import Citation
from kilin.tools.reference_check.languages import en
from kilin.tools.reference_check.tool import _citation_context, _cited_for
from tests.kilin.tools._shared._pdf_support import pdf_chunk
from tests.kilin.tools._shared._support import chunk
from tests.kilin.tools.reference_check._support import (
    PAPER,
    ReferenceCheckFixture,
)


class TestPublicationAttribution(unittest.TestCase):
    """Recognize sentences that only say a study was published."""

    def test_an_adverb_may_come_before_published(self) -> None:
        for sentence in (
            "The results of this study were published [22].",
            "The results of this study were recently published [23].",
            "This study was first published [4].",
            "The findings of the work have been previously published [5].",
        ):
            with self.subTest(sentence=sentence):
                self.assertTrue(en.PUBLICATION_ATTRIBUTION.match(sentence))
        for sentence in (
            "The results of this study were widely discussed [6].",
            "This study was recently replicated [7].",
            "The study reports that other work was published [8].",
        ):
            with self.subTest(sentence=sentence):
                self.assertIsNone(en.PUBLICATION_ATTRIBUTION.match(sentence))


class TestCitingSentences(ReferenceCheckFixture):

    def test_two_preceding_sentences_resolve_this_study(self) -> None:
        original = (
            "Software such as\nBRAPH implements these measures [2, 3]."
        )
        replacement = (
            "The second case study implements recursive feature "
            "elimination for schizophrenia classification. Most building "
            "blocks, including the classifiers, are reused from the "
            "standard distribution. The results of this study were "
            "published [2]. As shown in Figure 3, the project adds a "
            "single generator file."
        )
        self.chunks[0] = chunk(
            "p1", PAPER.replace(original, replacement), path="paper.md"
        )
        result, context = self._run((Path("paper.md"), "named"))
        self.assertGreater(result.summary["claims_checked"], 0)
        prompt = next(
            call.args[1] for call in context.ask_model.call_args_list
            if '"The results of this study were published [2]."' in
            call.args[1]
        )
        self.assertIn("The second case study implements", prompt)
        self.assertIn("Most building blocks", prompt)
        self.assertIn("Following context: ", prompt)
        self.assertIn("As shown in Figure 3", prompt)
        self.assertIn("Judge only what the cited sentence", prompt)
        queries = [call.args[0] for call in context.rank.call_args_list]
        self.assertTrue(any(
            "schizophrenia classification" in query
            and "results of this study were published" not in query
            for query in queries
        ))
        report = (
            self.root / result.summary["report"]
        ).read_text(encoding="utf-8")
        self.assertIn("*Preceding context used:*", report)
        self.assertIn("*Following context used:*", report)
        self.assertIn("*Evidence retrieval queries:*", report)
        self.assertIn("schizophrenia classification", report)
        traced = [
            call.kwargs["data"]
            for call in context.trace.emit.call_args_list
            if call.args[0] == "tool.reference_check.claim"
        ]
        publication = next(
            item for item in traced
            if "The results of this study" in item["citation_sentence"]
        )
        self.assertIn(
            "schizophrenia classification",
            publication["preceding_context"],
        )
        self.assertEqual(len(publication["retrieval_queries"]), 1)
        self.assertTrue(all(
            "published" not in query
            for query in publication["retrieval_queries"]
        ))
        self.assertIn("passages", publication)

    def test_context_of_a_sentence_joined_across_a_page(self) -> None:
        # The citing sentence starts at the end of page 3 and goes on, after
        # a figure caption, on page 4.
        head = "I.-u. Tiunn et al.\n\nSoftwareX 35 (2026) 102791\n\n"
        pages = (
            chunk("p2", f"{head}Second page text here.\n\n"),
            chunk("p3", f"{head}4.3. Standalone distribution\n\n"
                        "The third case study builds the Memory Capacity "
                        "distribution. The results of this study\n\n"),
            chunk("p4", f"{head}Fig. 2. Standard distribution. All results "
                        "can be reproduced.\n\nwere recently published "
                        "[23]. Unlike the previous examples, this case "
                        "differs."),
        )
        pages = [
            pdf_chunk(page.identifier, page.text, page=number)
            for number, page in enumerate(pages, start=2)
        ]
        sentences = split_sentences(pages, min_words=1)
        citing = next(
            sentence for sentence in sentences
            if "were recently published" in sentence.text
        )
        self.assertEqual(
            citing.text,
            "The results of this study were recently published [23].",
        )
        before, _ = _citation_context(sentences, {citing: []})
        self.assertEqual(
            before[citing],
            "The third case study builds the Memory Capacity distribution.",
        )

    def test_context_of_a_row_is_the_header_of_its_table(self) -> None:
        sentences = split_sentences([chunk(
            "a", "Many groups have measured this.\n"
            "| Study | Mice | Age |\n|---|---|---|\n"
            "| Ada et al. [1] | 20 | 45 |\n| Emmy et al. [2] | 30 | 47 |\n"
            "\nThey agree on this [3].",
        )], min_words=1)
        text, header, first, second, after = sentences
        before, following = _citation_context(
            sentences, {sentence: [] for sentence in sentences},
        )
        self.assertEqual(before, {first: header.text, second: header.text})
        self.assertEqual(following, {})
        self.assertEqual((text.header, after.header), (None, None))

    def test_context_respects_paragraphs_and_word_budget(self) -> None:
        text = (
            "A previous paragraph discusses an unrelated experiment.\n\n"
            "The second case study implements a classification pipeline. "
            "Most building blocks are reused from the main framework. "
            "The results of this study were published [22]. "
            "As shown in the next figure, a generator file is added.\n\n"
            "An unrelated new paragraph starts here."
        )
        sentences = split_sentences((chunk("p", text),), min_words=1)
        citing = next(
            sentence for sentence in sentences
            if "results of this study" in sentence.text
        )
        before, after = _citation_context(sentences, {citing: []})
        self.assertIn("The second case study", before[citing])
        self.assertIn("Most building blocks", before[citing])
        self.assertNotIn("unrelated experiment", before[citing])
        self.assertIn("As shown in the next figure", after[citing])
        self.assertNotIn("unrelated new paragraph", after[citing])

        lengthy = " ".join("antecedent" for _ in range(145))
        long_text = (
            f"{lengthy}. This study was published [22]. "
            "An additional supporting sentence follows."
        )
        sentences = split_sentences(
            (chunk("l", long_text),), min_words=1
        )
        citing = next(
            sentence for sentence in sentences
            if "This study was published" in sentence.text
        )
        before, after = _citation_context(sentences, {citing: []})
        total = (
            len(before.get(citing, "").split())
            + len(citing.text.split())
            + len(after.get(citing, "").split())
        )
        self.assertLessEqual(total, 140)

    def test_model_sees_markers_and_what_is_cited(self) -> None:
        self.chunks[0] = chunk("p1", PAPER.replace(
            "Software such as\nBRAPH implements these measures [2, 3].",
            "All teams tracked particles using an established tracking "
            "method [2, 3] and then analysed them.",
        ), path="paper.md")
        _, context = self._run((Path("paper.md"), "named"))
        self.assertIn("tracking method", self.chunks[0].text)
        prompt = next(
            call.args[1] for call in context.ask_model.call_args_list
            if "citing reference [2]" in call.args[1]
        )
        self.assertIn(
            'Reference [2] is cited for: "an established tracking method"',
            prompt,
        )
        self.assertIn("Preceding context:", prompt)

    def test_attribution_is_judged_as_the_whole_sentence(self) -> None:
        sentence = Sentence(
            Path("p.md"), 1,
            "Estimating it is hard, as already observed in the challenge "
            "[2].",
            chunk("s", "x"),
        )
        start = sentence.text.index("[2]")
        citation = Citation((2,), "2", sentence, start, start + 3)
        self.assertEqual(_cited_for(sentence, [citation], 2), "")

    def test_shared_marker_cites_a_list_as_a_whole(self) -> None:
        def cited_for(text: str, numbers: tuple[int, ...]) -> str:
            """Return what the first number is cited for in a sentence.

            Parameters
            ----------
            text: str
                The sentence, with one marker in brackets.
            numbers: tuple[int, ...]
                The marker's references.

            Returns
            -------
            str
                ``_cited_for`` for the first reference.

            """

            sentence = Sentence(Path("p.md"), 1, text, chunk("s", "x"))
            start, end = text.index("["), text.index("]") + 1
            marker = text[start + 1:end - 1]
            citation = Citation(numbers, marker, sentence, start, end)
            return _cited_for(sentence, [citation], numbers[0])

        long_list = (
            "Several studies identified protective genetic variants that "
            "reduce Aβ production, promoting its clearance, limiting tau "
            "phosphorylation and regulating microglial responses [11-18]."
        )
        self.assertEqual(cited_for(long_list, tuple(range(11, 19))), "")
        self.assertEqual(
            cited_for("It was applied to segmentation, tracking and "
                      "denoising [3-5].", (3, 4, 5)),
            "It was applied to segmentation, tracking and denoising",
        )
        self.assertEqual(
            cited_for("It was applied to segmentation, tracking and "
                      "denoising [3].", (3,)),
            "tracking and denoising",
        )


if __name__ == "__main__":
    unittest.main()
