"""Exercise explicit source-coverage wording without paper retrieval.

The same heuristic is used by source-first answering intents, regardless
of whether sources have scientific-paper cards or document headers.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.retrievals.source_coverage import (
    asks_for_all_sources,
    requested_source_count,
)


class TestSourceCoverage(unittest.TestCase):

    def test_explicit_all_source_requests(self):
        for question in (
            "Compare the datasets used in all five project papers.",
            "What does each study conclude?",
            "Review every document in this folder.",
            "What is common across the articles?",
            "Summarize all of them.",
            "Compare all of these.",
            "Compare all indexed sources.",
            "Evaluate all PDFs.",
            "ACROSS THESE WORKS, what changes?",
        ):
            with self.subTest(question=question):
                self.assertTrue(asks_for_all_sources(question))

    def test_subset_and_unrelated_questions_are_not_exhaustive(self):
        for question in (
            "Compare two papers.",
            "Review the five articles.",
            "How does this compare with the 2017 paper?",
            "Compare a.pdf and b.pdf.",
            "What is the evidence for memory consolidation?",
            "Review all the evidence in one specific paper.",
            "What is the most recent study?",
        ):
            with self.subTest(question=question):
                self.assertFalse(asks_for_all_sources(question))

    def test_code_wording_is_not_exhaustive(self):
        # Reproduced in issue 217, and in the paper's code example.
        for question in (
            "Explain which functions call newest_entry, and what each of "
            "them does with the entry it returns.",
            "Explain which functions in answering.py call strip_thinking, "
            "and why each of them needs to remove the model's reasoning.",
            "Explain how each function works.",
            "Explain how all of these classes work.",
            "How does every caller handle the source of the error?",
            "List all the source files.",
            "Which tests cover the parser, and what does each of them "
            "check?",
        ):
            with self.subTest(question=question):
                self.assertFalse(asks_for_all_sources(question))

    def test_them_can_still_mean_the_documents(self):
        for question in (
            "Read the five papers and summarize each of them.",
            "Which papers use fMRI data? Summarize all of them.",
            "Summarize each of the papers.",
            "Summarize each paper.",
            "Explain what each paper says about the method.",
        ):
            with self.subTest(question=question):
                self.assertTrue(asks_for_all_sources(question))


    def test_document_quantifiers_with_modifiers(self):
        """Keep the documentary noun meaning of works and modifiers."""

        for question in (
            "Summarize all the works.",
            "Compare each of the works.",
            "Review every work in the collection.",
            "Summarize each relevant peer-reviewed paper.",
            "Compare all of the selected scientific papers.",
            "Review every single document.",
            "Explain what each of the five articles concludes.",
            "Compare all five of our project papers.",
            "Summarize all the previous published works.",
            "Review all PDF files.",
            "Summarize the methods across the selected papers.",
            "What does each study's protocol involve?",
            "Compare all papers' results.",
        ):
            with self.subTest(question=question):
                self.assertTrue(asks_for_all_sources(question))

    def test_quantified_entities_do_not_quantify_documents(self):
        """Do not cross an entity or a preposition to reach a noun."""

        for question in (
            "Explain all functions in the sources.",
            "Explain all methods in the documents.",
            "How does each study participant respond?",
            "Compare all of these study participants.",
            "Explain every source file.",
            "Explain all source code.",
            "List all sources of error.",
            "Explain each paper title.",
            "Explain the two sources of the error.",
            "Describe all experiments, and compare two papers.",
            "Describe the two papers, and explain each experiment.",
            "Compare across two papers.",
            "Compare across the five papers.",
            "Summarize findings across the paper.",
            "Explain `all_papers` and `two papers` in sources.py.",
        ):
            with self.subTest(question=question):
                self.assertFalse(asks_for_all_sources(question))

    def test_pronoun_targets_and_incidental_mentions(self):
        """Use the preceding target, not a document-word override."""

        cases = {
            "Which functions in the source call f, and what does "
            "each of them do?": False,
            "Which functions parse PDF files, and what does each "
            "of them do?": False,
            "Explain which functions read documents, and how each of "
            "them works.": False,
            "Which functions read the documents? Explain each of them.":
                False,
            "Which functions in sources.py call `papers`? "
            "Describe all of them.": False,
            "Which methods in the papers are used? Compare each of them.":
                False,
            "Which participants are described in the studies? "
            "Compare all of them.": False,
            "Which papers describe functions? Summarize all of them.":
                True,
            "Which studies use these methods? Summarize each of them.":
                True,
            "Summarize each of them, including their methods.": True,
            "Compare all of them, including the experimental parameters.":
                True,
            "Compare all of these, including their methods.": True,
            "Which classes are used? Now read the papers. "
            "Summarize every one of them.": True,
            "Read the papers, then identify the functions. "
            "Explain each of them.": False,
            "Compare all of those models.": False,
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(asks_for_all_sources(question), expected)

    def test_implicit_document_policy(self):
        """A code preference suppresses only unresolved antecedents."""

        for question in (
            "Summarize each of them, including their methods.",
            "Compare all of these.",
            "Explain how each of them works.",
        ):
            with self.subTest(question=question):
                self.assertTrue(asks_for_all_sources(question))
                self.assertFalse(asks_for_all_sources(
                    question, allow_implicit_documents=False,
                ))
        for question in (
            "Which papers describe functions? Summarize all of them.",
            "Compare all of the selected papers.",
            "Summarize each peer-reviewed work.",
        ):
            with self.subTest(question=question):
                self.assertTrue(asks_for_all_sources(
                    question, allow_implicit_documents=False,
                ))


class TestRequestedSourceCount(unittest.TestCase):

    def test_counts_of_sources(self):
        cases = {
            "Review the five articles for their relevance.": 5,
            "Review the zero papers.": 0,
            "Review the one paper.": 0,
            "Summarize twenty articles.": 20,
            "Compare 12 articles.": 12,
            "Compare two papers on memory.": 2,
            "Do all 5 project papers use the same data?": 5,
            "How does it compare with the 2017 paper?": 0,
            "Which of the 3 groups grew fastest?": 0,
            "Summarize the paper.": 0,
        }
        for question, count in cases.items():
            with self.subTest(question=question):
                self.assertEqual(requested_source_count(question), count)


    def test_document_counts_and_compound_entities(self):
        """Count documentary subsets without borrowing unrelated words."""

        cases = {
            "Explain the two sources of the error.": 0,
            "Compare three study participants.": 0,
            "Inspect 12 source files.": 0,
            "Describe all experiments and compare two papers.": 2,
            "Compare across the five papers.": 5,
            "Compare all five of our project papers.": 5,
            "Compare the two relevant peer-reviewed papers.": 2,
            "Review every work in the collection.": 0,
            "Review three works.": 3,
            "Review 12 PDF files.": 12,
            "Review 2.5 articles.": 0,
            "Explain `two papers` in sources.py.": 0,
        }
        for question, expected in cases.items():
            with self.subTest(question=question):
                self.assertEqual(requested_source_count(question), expected)


if __name__ == "__main__":
    unittest.main()
