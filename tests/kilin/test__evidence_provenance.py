"""Exercise physical source provenance without model inference.

These regression tests use identical excerpts on different PDF pages and
verify the metadata used by retrieval, prompting, persistence, and previews.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
import unittest

from kilin import rag
from kilin._evidence_provenance import (
    _chunk_evidence, _exact_evidence_identity, _page_from_section,
)
from kilin.chunking import Chunk
from kilin.gui._reference_preview import (
    _reference_context, _saved_reference_context,
)
from kilin.retrievals.evidence_budget import evidence_block
from kilin.tools._shared.sentences import Sentence
from kilin.tools.find_passages.tool import _evidence
from tests.kilin._rag_support import _turn


def _chunk(page: int) -> Chunk:
    """Return a page-local passage with deliberately repeated text."""

    return Chunk(
        identifier=f"page-{page}", path=Path("paper.pdf"),
        text="Identical excerpt on two different physical pages.",
        start_line=2, end_line=2, kind="pdf_page", symbol=None,
        section=f"Page {page}",
    )


class TestEvidenceProvenance(unittest.TestCase):

    def test_document_evidence_and_prompt_keep_page(self) -> None:
        chunks = (_chunk(2), _chunk(7))
        evidence = rag._document_evidence(SimpleNamespace(chunks=chunks))
        self.assertEqual([item.page for item in evidence], [2, 7])
        self.assertEqual([item.text for item in evidence],
                         [chunk.text for chunk in chunks])
        prompt = rag._answer_prompt("Where?", evidence, None)
        self.assertIn("[1] paper.pdf | Page 2 | Lines 2-2", prompt)
        self.assertIn("[2] paper.pdf | Page 7 | Lines 2-2", prompt)
        self.assertIn("Citation numbers are not PDF page", prompt)
        self.assertIn(evidence_block(evidence[1], 2), prompt)

    def test_question_about_pages_asks_to_name_them(self) -> None:
        """Ask 250 Q4 for its pages, after earlier answers without any."""

        question = ("Give the wavelength, exposure and frame count of the "
                    "three instruments, citing each physical page.")
        evidence = rag._document_evidence(SimpleNamespace(
            chunks=(_chunk(1), _chunk(4), _chunk(3)),
        ))
        earlier = ("EARLIER CHAT CONTEXT (compact excerpts; not source "
                   "evidence)\n\nEarlier turn 1\nUser: What calibration "
                   "wavelength does LARK-01 have?\nAssistant excerpt: "
                   "LARK-01's calibration wavelength is 520 nm.")
        prompt = rag._answer_prompt(question, evidence,
                                    compact_context=earlier)
        order = [prompt.index(text) for text in (
            "Citation numbers are not PDF page", earlier,
            "The question asks for pages. Name the page of each cited "
            "passage in the text",
            "Answer this question as asked",
        )]
        self.assertEqual(order, sorted(order))
        self.assertEqual(prompt.count("The question asks for pages."), 1)

    def test_only_questions_about_pages_ask_to_name_them(self) -> None:
        """Leave the prompt of all other questions as it was."""

        pages = (rag.Evidence(**_chunk_evidence(_chunk(3), 1)),)
        for question, expected in (
            ("On which page is the exposure time?", True),
            ("What pages describe the calibration?", True),
            ("Cite the page for each value.", True),
            ("List the values with their page numbers.", True),
            ("Include the exact physical pages.", True),
            # 250 Q5, and other uses of the word.
            ("From the scanned page, give the ORCHID-17 exposure.", False),
            ("How many pages does paper.pdf have?", False),
            ("Summarize paper.pdf in one page.", False),
            ("What does the table say, with page 3 as the source?", False),
            ("Which page size does the journal require?", False),
            ("What is the exposure time?", False),
        ):
            with self.subTest(question=question):
                self.assertEqual(
                    "The question asks for pages."
                    in rag._answer_prompt(question, pages), expected,
                )
        # 060 Q7 asks for a web page. Its evidence is code, without pages.
        code = (replace(pages[0], path=Path("js_file_B.html"), page=None),)
        self.assertNotIn(
            "The question asks for pages.",
            rag._answer_prompt("Which page calls js_function_A?", code),
        )

    def test_distinct_pages_survive_evidence_reuse(self) -> None:
        first = rag.Evidence(**_chunk_evidence(_chunk(2), 1))
        second = rag.Evidence(**_chunk_evidence(_chunk(7), 2))
        merged = rag._merge_evidence(((first,), (second,), (first,)))
        self.assertEqual([item.page for item in merged], [2, 7])
        self.assertNotEqual(_exact_evidence_identity(first),
                            _exact_evidence_identity(second))

    def test_known_page_and_legacy_turn_round_trip(self) -> None:
        known = rag.Evidence(**_chunk_evidence(_chunk(7), 1))
        unknown = replace(known, citation=2, page=None)
        data = rag._turn_to_data(_turn(evidence=(known, unknown)))
        self.assertEqual(data["evidence"][0]["page"], 7)
        self.assertNotIn("page", data["evidence"][1])
        self.assertEqual(rag._turn_from_data(data).evidence,
                         (known, unknown))
        for invalid in (False, 0, -1, "7", 7.0):
            with self.subTest(page=invalid):
                data["evidence"][0]["page"] = invalid
                with self.assertRaises(ValueError):
                    rag._turn_from_data(data)

    def test_non_pdf_sections_are_not_page_numbers(self) -> None:
        self.assertIsNone(_page_from_section(Path("notes.md"), "Page 7"))
        self.assertIsNone(_page_from_section(Path("paper.pdf"), "Page 0"))
        self.assertIsNone(_page_from_section(Path("paper.pdf"), "Page 7a"))
        self.assertEqual(_page_from_section(Path("paper.PDF"), "Page 7"), 7)

    def test_cross_page_sentence_has_two_citations(self) -> None:
        first, second = _chunk(2), _chunk(3)
        sentence = Sentence(
            first.path, 2, first.text + " " + second.text, first,
            continuation_chunks=(second,),
        )
        citations, records = _evidence([sentence])
        self.assertEqual(citations, {first.identifier: 1,
                                     second.identifier: 2})
        self.assertEqual([item["page"] for item in records], [2, 3])
        self.assertEqual([item["text"] for item in records],
                         [first.text, second.text])


class TestReferencePagePreview(unittest.TestCase):

    def test_known_page_wins_over_first_text_match(self) -> None:
        text = "First\nRepeated\nEnd\fSecond\nRepeated\nEnd"
        preview = _reference_context(text, "Repeated", 2, 2, True, page=2)
        self.assertEqual(preview["page"], 2)
        self.assertEqual(preview["lines"][0]["text"], "Second")
        self.assertFalse(preview["note"])

    def test_unknown_page_is_not_guessed(self) -> None:
        text = "First\nRepeated\fSecond\nRepeated"
        preview = _reference_context(text, "Repeated", 2, 2, True)
        self.assertIsNone(preview["page"])
        self.assertTrue(preview["note"])
        self.assertEqual(len(preview["lines"]), 1)

    def test_changed_page_does_not_redirect_to_another(self) -> None:
        text = "First\nRepeated\fSecond\nChanged"
        preview = _reference_context(text, "Repeated", 2, 2, True, page=2)
        self.assertEqual(preview["page"], 2)
        self.assertIn("could not be verified", preview["note"])
        self.assertEqual(preview["lines"][0]["text"], "Repeated")

    def test_unavailable_source_keeps_saved_page(self) -> None:
        preview = _saved_reference_context("Excerpt", 12, "Missing", page=7)
        self.assertEqual(preview["page"], 7)
        self.assertEqual(preview["start_line"], 12)

    def test_unknown_page_uses_saved_passage_even_for_unique_match(self):
        preview = _reference_context("A\fBefore\nB\nAfter", "B", 9, 9,
                                     True)
        self.assertIsNone(preview["page"])
        self.assertIn("Physical page not recorded", preview["note"])
        self.assertEqual(preview["start_line"], 9)
        self.assertEqual(preview["lines"], [
            {"number": 9, "text": "B", "highlighted": True},
        ])
