"""Test which documents a search needs that a request names by their kind.

A model has said of each file that is no paper what it is. "The letter" is
the file that is a letter.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import Mock

from kilin._document_resolution import (
    DocumentResolution, named_files, resolve_documents, with_documents_by_kind,
)
from kilin.tools import EarlierTurn, ToolRequest

# The files of a mountain hut, with sentences in the forms that models use.
CARDS = {
    "berger2018.pdf": {"title": "Snow on old roofs", "year": "2018",
                       "authors": "Ada Berger and Ivo Lenz"},
    "costa2021.pdf": {"title": "How much water a hut needs", "year": "2021",
                      "authors": "Rui Costa"},
    "warden_2019.txt": {"no_paper": (
        "The provided excerpts do not represent a scientific paper. They "
        "appear to be a letter or correspondence, not original research.")},
    "roof_lease.md": {"no_paper": (
        "The provided excerpts describe a lease agreement between a club and "
        "a farmer, not a scientific paper.")},
    "bill_tiles.pdf": {"no_paper": (
        "The provided excerpts are not a scientific paper but rather a "
        "commercial invoice or transaction record.")},
    "stove.md": {"no_paper": (
        "The source is a user manual for a stove, not a scientific paper.")},
    "hut_book_june.md": {"no_paper": (
        "The excerpts are from a logbook, not a scientific paper.")},
    "hut_book_july.md": {"no_paper": (
        "The excerpts represent a logbook and do not represent a paper.")},
    "water.md": {"no_paper": (
        "The excerpts are part of some notes on water, not a paper.")},
}


def decide(question, files=tuple(CARDS), *, cards=None, earlier=(),
           documents=None):
    """Return the status and the names of the documents."""
    known = tuple(map(Path, files))
    documents = known if documents is None else documents
    cards = {Path(name): card for name, card in (
        CARDS if cards is None else cards).items()}
    decision = resolve_documents(
        ToolRequest(question, question, earlier=earlier),
        Mock(return_value="ALL"), known, cards=cards, documents=documents,
        widen=True,
    )
    decision = with_documents_by_kind(
        decision, question, known, cards=cards, documents=documents)
    return decision.status, [path.name for path in decision.paths]


class TestDocumentsBesideNamedOnes(unittest.TestCase):

    def check(self, cases, **options):
        for question, status, names in cases:
            with self.subTest(question=question):
                self.assertEqual(
                    decide(question, **options), (status, names.split()))

    def test_named_by_what_the_model_says(self):
        self.check((
            ("Does the letter agree with berger2018.pdf?",
             "restricted", "berger2018.pdf warden_2019.txt"),
            ("Is the invoice higher than roof_lease.md allows?",
             "restricted", "roof_lease.md bill_tiles.pdf"),
            ("Does our lease cover what bill_tiles.pdf lists?",
             "restricted", "bill_tiles.pdf roof_lease.md"),
            ("Did they heat as the manual of the stove says, going by "
             "hut_book_june.md?", "restricted",
             "hut_book_june.md stove.md"),
            ("Is the letter's date before that of roof_lease.md?",
             "restricted", "roof_lease.md warden_2019.txt"),
            # The author names a document too.
            ("Do the notes confirm what Costa found?",
             "restricted", "costa2021.pdf water.md"),
        ))

    def test_all_words_of_the_file_name(self):
        # Also where no model has described the files.
        self.check((
            ("Does the roof lease mention what bill_tiles.pdf lists?",
             "restricted", "bill_tiles.pdf roof_lease.md"),
        ), cards={})

    def test_a_noun_alone_needs_the_sentence(self):
        self.check((
            ("Does the new lease agree with costa2021.pdf?", "restricted",
             "costa2021.pdf new_lease.md"),
        ), files=("costa2021.pdf", "new_lease.md"), cards={})
        # "The water" is mostly no document, although a file is called so.
        self.check((
            ("Does the water last as long as costa2021.pdf expects?",
             "restricted", "costa2021.pdf"),
            ("Does the lease agree with costa2021.pdf?",
             "restricted", "costa2021.pdf"),
        ), cards={})

    def test_words_that_only_name_the_subject(self):
        self.check((
            ("How long does the stove burn in berger2018.pdf?",
             "restricted", "berger2018.pdf"),
            ("Does the farmer pay for the snow, going by berger2018.pdf?",
             "restricted", "berger2018.pdf"),
            ("Does the club need as much water as costa2021.pdf says?",
             "restricted", "costa2021.pdf"),
        ))

    def test_parts_of_the_named_document(self):
        self.check((
            ("Is the letter in berger2018.pdf signed?",
             "restricted", "berger2018.pdf"),
            ("Is the manual that berger2018.pdf cites any good?",
             "restricted", "berger2018.pdf"),
            ("How long is the manual according to berger2018.pdf?",
             "restricted", "berger2018.pdf"),
            ("Is the logbook complete, going by hut_book_june.md?",
             "restricted", "hut_book_june.md"),
            ("Was the letter B left out of costa2021.pdf?",
             "restricted", "costa2021.pdf"),
            ("Who signs the lease in roof_lease.md?",
             "restricted", "roof_lease.md"),
            ("Is the lease still valid, given roof_lease.md?",
             "restricted", "roof_lease.md"),
        ))

    def test_the_named_document_only_tells_of_it(self):
        self.check((
            ("Does costa2021.pdf mention the letter?",
             "restricted", "costa2021.pdf"),
            ("In costa2021.pdf, how long is the manual?",
             "restricted", "costa2021.pdf"),
            ("In costa2021.pdf: how long is the manual?",
             "restricted", "costa2021.pdf"),
            # It is needed to answer this.
            ("Does costa2021.pdf follow the manual?",
             "restricted", "costa2021.pdf stove.md"),
        ))

    def test_several_that_fit(self):
        self.check((
            # A plural means all of them.
            ("Do the logbooks confirm costa2021.pdf?", "restricted",
             "costa2021.pdf hut_book_june.md hut_book_july.md"),
            # One of them is meant, and nobody knows which.
            ("Does the logbook confirm costa2021.pdf?",
             "preferred", "costa2021.pdf"),
        ))

    def test_papers(self):
        self.check((
            ("Does the letter agree with the papers and roof_lease.md?",
             "restricted",
             "roof_lease.md warden_2019.txt berger2018.pdf costa2021.pdf"),
            # "The paper" is the named one, not the other.
            ("Is the paper costa2021.pdf long, and does the letter say so?",
             "restricted", "costa2021.pdf warden_2019.txt"),
        ))

    def test_a_paper_named_by_its_kind(self):
        cards = {"thesis_ohm.pdf": {"title": "Wind"}, "a.md": {"no_paper": (
            "The text is a sketch, not a paper.")}}
        self.check((
            ("Does a.md fit what the thesis measured?",
             "restricted", "a.md thesis_ohm.pdf"),
        ), files=tuple(cards), cards=cards)

    def test_beside_a_search_of_the_project(self):
        # The found ones come first.
        self.check((
            ("Compare the letter with roof_lease.md.",
             "restricted", "roof_lease.md warden_2019.txt"),
            ("Compare the letter and our prices with bill_tiles.pdf.",
             "preferred", "bill_tiles.pdf warden_2019.txt"),
            ("Compare roof_lease.md, bill_tiles.pdf and the letter with "
             "our prices.", "preferred",
             "roof_lease.md bill_tiles.pdf warden_2019.txt"),
            ("Compare roof_lease.md, bill_tiles.pdf and the letter with "
             "each other.", "restricted",
             "roof_lease.md bill_tiles.pdf warden_2019.txt"),
            ("Compare the letter and all other files with roof_lease.md.",
             "preferred", "roof_lease.md warden_2019.txt"),
            ("Use the project evidence to compare the letter with "
             "roof_lease.md.", "preferred",
             "roof_lease.md warden_2019.txt"),
            ("Compare our prices with bill_tiles.pdf.",
             "preferred", "bill_tiles.pdf"),
            ("Compare the logbook with bill_tiles.pdf.",
             "preferred", "bill_tiles.pdf"),
        ))

    def test_document_of_an_earlier_turn(self):
        earlier = (EarlierTurn(1, "Summarize roof_lease.md.",
                               paths=(Path("roof_lease.md"),)),)
        self.check((
            ("Does the letter contradict it?",
             "restricted", "roof_lease.md warden_2019.txt"),
            ("When does it end?", "restricted", "roof_lease.md"),
        ), earlier=earlier)

    def test_document_that_the_last_answer_cites(self):
        # It comes first, then the project, as without the letter.
        earlier = (EarlierTurn(
            1, "What does the club pay?", (Path("roof_lease.md"),),
            answer="Forty [1].", citations=(1,),
            source_resolution=DocumentResolution("project").record()),)
        self.check((
            ("What are its limits, and does the letter agree?",
             "preferred", "roof_lease.md warden_2019.txt"),
        ), earlier=earlier)

    def test_only_documents_that_the_request_may_read(self):
        self.check((
            ("Does the letter agree with berger2018.pdf?",
             "restricted", "berger2018.pdf"),
        ), documents=(Path("berger2018.pdf"), Path("costa2021.pdf")))

    def test_what_needs_no_other_documents(self):
        self.check((
            ("What does the letter say about the snow?", "project", ""),
            ("Does the letter agree with missing.pdf?", "unresolved", ""),
        ))

    def test_file_that_is_no_paper_has_no_year(self):
        # "warden_2019.txt" is no paper of 2019.
        status, names = decide("What does the 2019 paper say?")
        self.assertEqual((status, names), ("unresolved", []))
        found = named_files(
            "Shorten the 2019 paper.", tuple(map(Path, CARDS)),
            cards={Path(name): card for name, card in CARDS.items()},
            authors=True)
        self.assertEqual(found.asked, ())


if __name__ == "__main__":
    unittest.main()
