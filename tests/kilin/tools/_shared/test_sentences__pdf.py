"""Protect reconstructed PDF claims, their positions and citation context.

Exercise the ordinary splitter, citation scanner and evidence construction
with physical page coordinates, without invoking a language model.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from dataclasses import replace
import unittest

from kilin.chunking import chunk_source_units
from kilin.sources.pdf_marks import MARKS_KIND, Mark, marks_text
from kilin.sources.sources import SourceUnit
from kilin.tools._shared.sentences import Sentence, split_sentences
from kilin.tools.find_passages.tool import _evidence, _sentence_citations
from kilin.tools.reference_check import _configuration
from kilin.tools.reference_check._citations import find_citations
from kilin.tools.reference_check.tool import _citation_context
from tests.kilin.tools._shared._pdf_support import pdf_chunk


class TestPDFSentenceReconstruction(unittest.TestCase):
    """Verify source boundaries independently of model judgement."""

    def _scan(self, chunks):
        sentences = split_sentences(chunks, min_words=1)
        scan = find_citations(
            chunks, 25, None, _configuration.CITATION_RULES,
        )
        # The independent scans must use the same sentence keys, including
        # where continuation metadata is present.
        markers = {}
        for citation in scan.citations:
            self.assertIn(citation.sentence, sentences)
            markers.setdefault(citation.sentence, []).append(citation)
        before, after = _citation_context(sentences, markers)
        return sentences, scan.citations, before, after

    def test_caption_link_and_three_chunks_keep_body_state(self):
        chunks = [
            pdf_chunk("a", "Prior work is described. The results of this "
                      "study", page=3),
            pdf_chunk("b", "Fig. 2. Caption describes the model [24].\n\n"
                      "https://doi.org/10.1371/x.g001\n\n"
                      "were recently published\n", page=4),
            pdf_chunk("c", "in a previous report [23]. Next sentence here.",
                      page=4, line=6),
        ]
        sentences, citations, before, _ = self._scan(chunks)
        self.assertEqual([s.text for s in sentences], [
            "Prior work is described.",
            "The results of this study were recently published in a "
            "previous report [23].",
            "Fig. 2.",
            "Caption describes the model [24].",
            "https://doi.org/10.1371/x.g001",
            "Next sentence here.",
        ])
        body, caption = sentences[1], sentences[3]
        self.assertEqual([(c.numbers, c.sentence) for c in citations], [
            ((23,), body), ((24,), caption),
        ])
        self.assertEqual(before[body], "Prior work is described.")
        self.assertIs(body.chunk, chunks[0])
        self.assertEqual(body.continuation_chunks, tuple(chunks[1:]))
        self.assertIs(caption.chunk, chunks[1])
        self.assertEqual(sentences[4].line, 3)
        self.assertEqual(sentences[5].line, 6)
        self.assertEqual(body.source_offset, chunks[0].text.index("The"))
        numbers, evidence = _evidence([body])
        self.assertEqual(_sentence_citations(body, numbers), "[1] [2] [3]")
        self.assertEqual([item["text"] for item in evidence],
                         [chunk.text for chunk in chunks])

    def test_caption_only_chunk_and_short_initial_fragment(self):
        for prefix in ("Results", "Our results"):
            with self.subTest(prefix=prefix):
                chunks = [
                    pdf_chunk("a", "Unrelated paragraph.\n\n"
                              "Prior work describes cells. " + prefix,
                              page=3),
                    pdf_chunk("b", "Fig. 2. Caption shows cells.\n\n",
                              page=4),
                    pdf_chunk("c", "were recently published [23].",
                              page=4, line=3),
                ]
                sentences, citations, before, _ = self._scan(chunks)
                body = citations[0].sentence
                self.assertEqual(body.text,
                                 prefix + " were recently published [23].")
                self.assertEqual(before[body], "Prior work describes cells.")
                self.assertEqual(body.line, 3)
                self.assertEqual(body.continuation_chunks, (chunks[2],))
                self.assertEqual([s.text for s in sentences], [
                    "Unrelated paragraph.", "Prior work describes cells.",
                    body.text, "Fig. 2.", "Caption shows cells.",
                ])
                # A short prefix below the minimum must still be restored
                # before its independently processed caption.
                filtered = split_sentences(chunks, min_words=4)
                self.assertIn(body.text, [s.text for s in filtered])
                self.assertNotIn("were recently published [23].",
                                 [s.text for s in filtered])

    def test_overlap_with_partial_caption_opening_is_not_a_page(self):
        chunks = [
            pdf_chunk("a", "Body text here.\n\nSupplementary Fig. 7. We "
                      "calculated the statistical", page=4),
            pdf_chunk("b", "Supplementary Fig. 7. We calculated the "
                      "statistical significance for the two groups.\n\n"
                      "schizophrenia and bipolar disorder share genes [23].",
                      page=4, line=3),
        ]
        sentences, citations, _, _ = self._scan(chunks)
        self.assertEqual([s.text for s in sentences], [
            "Body text here.", "Supplementary Fig. 7.",
            "We calculated the statistical significance for the two groups.",
            "schizophrenia and bipolar disorder share genes [23].",
        ])
        self.assertEqual([c.sentence for c in citations], [sentences[-1]])

    def test_caption_continues_across_verified_overlapping_chunks(self):
        chunks = [
            pdf_chunk("a", "Prior work is described. The results", page=3),
            pdf_chunk("b", "Fig. 2. An illustration of the\nmain experiment "
                      "and data.\n\n", page=4),
            pdf_chunk("c", "main experiment and data.\n\nwere recently "
                      "published [23]. Next sentence here.", page=4, line=2),
        ]
        sentences, citations, _, _ = self._scan(chunks)
        self.assertEqual([s.text for s in sentences], [
            "Prior work is described.",
            "The results were recently published [23].", "Fig. 2.",
            "An illustration of the main experiment and data.",
            "Next sentence here.",
        ])
        self.assertEqual(citations[0].sentence, sentences[1])
        self.assertIs(sentences[3].chunk, chunks[1])
        self.assertEqual(sentences[4].line, 4)

    def test_completed_overlapping_sentence_is_not_counted_twice(self):
        chunks = [
            pdf_chunk("a", "Cells were grown\nunder controlled conditions "
                      "[23].\n", page=4),
            pdf_chunk("b", "under controlled conditions [23].\n"
                      "Next sentence here.", page=4, line=2),
        ]
        sentences, citations, _, _ = self._scan(chunks)
        self.assertEqual([s.text for s in sentences], [
            "Cells were grown under controlled conditions [23].",
            "Next sentence here.",
        ])
        self.assertEqual([c.sentence for c in citations], [sentences[0]])

    def test_missing_reversed_or_partial_page_does_not_authorize_join(self):
        first = pdf_chunk("a", "The results of this study", page=3)
        text = "Fig. 2. Caption shows cells.\n\nwere published [23]."
        for second in (
            pdf_chunk("b", text, page=5),
            pdf_chunk("b", text, page=2),
            pdf_chunk("b", text, page=4, line=8),
            replace(pdf_chunk("b", text, page=4), section=None),
            pdf_chunk("b", text, page=4, path="other.pdf"),
        ):
            with self.subTest(chunk=second):
                _, citations, _, _ = self._scan([first, second])
                self.assertEqual([c.sentence.text for c in citations],
                                 ["were published [23]."])
                self.assertIs(citations[0].sentence.chunk, second)

    def test_nonconsecutive_same_page_lines_do_not_authorize_join(self):
        chunks = [
            pdf_chunk("a", "The results of this study", page=4),
            pdf_chunk("b", "were recently published [23].", page=4, line=9),
        ]
        _, citations, _, _ = self._scan(chunks)
        self.assertEqual(citations[0].sentence.text,
                         "were recently published [23].")

    def test_quick_sample_does_not_join_even_consecutive_pages(self):
        chunks = [
            pdf_chunk("a", "The results of this study", page=3),
            pdf_chunk("b", "Fig. 2. Caption shows cells.\n\nwere recently "
                      "published [23].", page=4),
        ]
        sentences = split_sentences(chunks, min_words=1,
                                    join_across_chunks=False)
        self.assertEqual([s.text for s in sentences], [
            "The results of this study", "Fig. 2.", "Caption shows cells.",
            "were recently published [23].",
        ])
        self.assertTrue(all(not s.continuation_chunks for s in sentences))

    def test_non_pdf_does_not_activate_caption_reconstruction(self):
        first = pdf_chunk("a", "The results of this study", page=3)
        second = pdf_chunk("b", "Fig. 2. Caption shows cells.\n\nwere "
                           "published [23].", page=4)
        for kind in ("markdown", "latex", "python"):
            with self.subTest(kind=kind):
                chunks = [replace(c, kind=kind, section=None)
                          for c in (first, second)]
                _, citations, _, _ = self._scan(chunks)
                self.assertEqual([c.sentence.text for c in citations],
                                 ["were published [23]."])

    def test_identical_words_across_pages_are_not_an_overlap(self):
        chunks = [
            pdf_chunk("a", "Measurements were very", page=3),
            pdf_chunk("b", "Fig. 2. Caption shows cells.\n\nvery reliable "
                      "[23].", page=4),
        ]
        _, citations, _, _ = self._scan(chunks)
        self.assertEqual(citations[0].sentence.text,
                         "Measurements were very very reliable [23].")

    def test_sentence_identity_ignores_additional_provenance(self):
        chunk = pdf_chunk("a", "A sentence is here.", page=1)
        sentence = split_sentences([chunk], min_words=1)[0]
        plain = Sentence(chunk.path, 1, sentence.text, chunk)
        self.assertEqual(sentence, plain)
        self.assertEqual(hash(sentence), hash(plain))

    def test_marks_do_not_interrupt_a_sentence(self):
        """Join a sentence over two pages, with a mark between them."""

        pages = [
            pdf_chunk("1", "The boats leave. The results of this study\n",
                      page=1),
            pdf_chunk("2", "were recently published in a report [23].\n",
                      page=2),
        ]
        text = marks_text([Mark("From tides.example.org on 1 May. See: Terms.",
                                (1, 2)), Mark("DRAFT", (1, 2), True)])
        marks = replace(pages[0], identifier="m", text=text, start_line=9,
                        end_line=10, kind=MARKS_KIND)
        expected = split_sentences(pages, min_words=2)
        self.assertEqual(expected[-1].text, "The results of this study were "
                         "recently published in a report [23].")
        found = split_sentences([pages[0], marks, pages[1]], min_words=2)
        self.assertEqual(
            [sentence for sentence in found if sentence.chunk != marks],
            expected,
        )
        own = [sentence for sentence in found if sentence.chunk == marks]
        self.assertEqual([(item.line, item.text) for item in own],
                         list(enumerate(text.splitlines(), start=9)))
        for item in own:
            self.assertTrue(text[item.source_offset:].startswith(item.text))

    def test_actual_chunker_splits_caption_and_body(self):
        texts = [
            "Prior work describes cells. The results of this study\n",
            "Fig. 2. Caption shows the model [24].\n\n"
            "An additional caption sentence describes cells.\n\n"
            "were recently published in a previous report [23].\n"
            "Next sentence here.\n",
        ]
        units = [
            SourceUnit(path=pdf_chunk(str(page), text, page=page).path,
                       text=text, start_line=1,
                       end_line=len(text.splitlines()), kind="pdf_page",
                       section=f"Page {page}")
            for page, text in enumerate(texts, start=3)
        ]
        chunks = chunk_source_units(
            units, count_tokens=lambda text: len(text.split()),
            target_tokens=10, max_tokens=12, overlap_tokens=2,
        )
        self.assertGreater(len(chunks), 2)
        sentences, citations, _, _ = self._scan(chunks)
        self.assertEqual([c.numbers for c in citations], [(24,), (23,)])
        # A capitalized caption paragraph is ambiguous: do not infer a
        # body join across it. Neither citation is lost or reassigned.
        self.assertEqual(citations[0].sentence.text,
                         "Caption shows the model [24].")
        self.assertTrue(any("published" in s.text for s in sentences))

    def test_actual_chunker_recovers_body_across_two_captions(self):
        texts = [
            "Prior work describes cells. The results of this study\n",
            "Fig. 2. Caption shows the model [24].\n\n"
            "Table 1. Table describes the measured cells.\n\n"
            "were recently published in a previous report [23].\n"
            "Next sentence here.\n",
        ]
        units = [
            SourceUnit(path=pdf_chunk(str(page), text, page=page).path,
                       text=text, start_line=1,
                       end_line=len(text.splitlines()), kind="pdf_page",
                       section=f"Page {page}")
            for page, text in enumerate(texts, start=3)
        ]
        chunks = chunk_source_units(
            units, count_tokens=lambda text: len(text.split()),
            target_tokens=10, max_tokens=12, overlap_tokens=2,
        )
        self.assertGreater(len(chunks), 2)
        sentences, citations, before, _ = self._scan(chunks)
        self.assertEqual([c.numbers for c in citations], [(23,), (24,)])
        body = citations[0].sentence
        self.assertEqual(body.text, "The results of this study were recently "
                                    "published in a previous report [23].")
        self.assertEqual(before[body], "Prior work describes cells.")
        self.assertEqual(citations[1].sentence.text,
                         "Caption shows the model [24].")
        self.assertIn("Table describes the measured cells.",
                      [s.text for s in sentences])


if __name__ == "__main__":
    unittest.main()
