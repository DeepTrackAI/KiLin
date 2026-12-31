"""Check which of a question's terms a quick answer searches for."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

import json
from types import SimpleNamespace
import unittest

from kilin.tools._shared.term_filter import (
    content_terms, matched_terms, term_hits,
)
from tests.kilin.tools._shared._support import chunk


class TestTermFilter(unittest.TestCase):
    """Separate matched terms, absent content and names of documents."""

    def test_matched_terms_occur_in_a_passage(self) -> None:
        passages = (chunk("a", "Images used a 37 ms exposure at 22 C."),
                    chunk("b", "The Exposure-Time ramp is in Table 2."))
        self.assertEqual(
            matched_terms(("pixel size", "exposure time", "table 2", "ramps"),
                          passages),
            ("exposure time", "table 2"),
        )
        self.assertEqual(matched_terms(("ramp",), ()), ())

    def test_small_words_are_no_search_terms(self) -> None:
        """"Do they differ?" is not about passages with the word "they"."""

        passages = (chunk("a", "They sell bells to the US, as we all do."),
                    chunk("b", "The two bells ring at noon, IT says."))
        for question, named, expected in (
            ("Do they differ?", ["they"], ()),
            ("Which of them is louder?", ["them"], ()),
            ("How do these two differ?", ["these two", "How"], ()),
            ("Who is right, the first study or the other one?",
             ["the other one", "Who"], ()),
            # One small word does not spoil the others.
            ("How loud are they, the bells?", ["they", "bells"], ("bells",)),
            ("What do we know about the two bells?", ["the two bells"],
             ("the two bells",)),
            # In capital letters, it is a name.
            ("What is sold in the US?", ["US"], ("US",)),
            ("What does IT say about them?", ["IT", "them"], ("IT",)),
        ):
            with self.subTest(question=question, named=named):
                context = SimpleNamespace(
                    ask_router=lambda *_, named=named: json.dumps(
                        {"terms": named}))
                terms, hits = term_hits(question, context, passages)
                self.assertEqual(terms, expected)
                self.assertEqual(bool(hits), bool(expected))

    def test_phrases_for_linked_files_are_not_content(self) -> None:
        for term, content in (
            ("linked supplement", False),
            ("its linked supplementary evidence", False),
            ("currently linked supporting material", False),
            ("Supporting Information", False),
            ("attached cells", True),
            ("supporting layer", True),
            ("supplementary figure 3", True),
            ("materials", True),
            ("evidence", True),
        ):
            with self.subTest(term=term):
                self.assertEqual(
                    content_terms((term,), f"What about {term}?"),
                    (term,) if content else (),
                )

    def test_source_names_are_not_content(self) -> None:
        for terms, question, names, expected in (
            (("paper_a.md", "dwell time"),
             "What dwell time does paper_a.md use?", ("paper_a.md",),
             ("dwell time",)),
            (("paper_a",), "What does Paper_A report?", ("paper_a",), ()),
            (("Smith",), "What does the  Smith paper report?",
             ("the  smith paper",), ()),
            # The word also stands on its own, so it is asked about.
            (("dwell",), "Which dwell does dwell_study.md use?",
             ("dwell_study.md",), ("dwell",)),
            (("paper_a.md",), "What does paper_a.md use?", (),
             ("paper_a.md",)),
            # A model writes other apostrophes and dashes than the user.
            (("dog's gait", "o'hara-lee"), "The dog’s gait in O’Hara–Lee?",
             ("O'Hara–Lee",), ("dog's gait",)),
            (("dog’s gait",), "What is the dog's gait?", (), ("dog’s gait",)),
        ):
            with self.subTest(question=question, names=names):
                self.assertEqual(content_terms(terms, question, names),
                                 expected)


if __name__ == "__main__":
    unittest.main()
