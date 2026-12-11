"""Exercise complete author tokens without losing explicit file names.

These regression tests protect the author-matching fallback against code
identifiers while retaining the established literature naming behavior.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.retrievals.document_reading import named_paths


class TestAuthorNames(unittest.TestCase):

    def test_numeric_and_qualified_identifiers_do_not_name_documents(self):
        paths = [
            Path("docs/model2024_overview.md"),
            Path("docs/model2026_management.md"),
            Path("docs/model2020.md"),
            Path("docs/model2024.md"),
            Path("docs/package2026.md"),
            Path("docs/model_review.md"),
        ]
        for question in (
            "How does model2024_loader() report progress?",
            "Explain model2024loader() and model2024_2.",
            "Explain package.model2024() in detail.",
            "Explain model2024.load() in detail.",
            "Explain package2026.model() in detail.",
            "How does package.model report progress?",
            "How does package.Model's output change?",
            "Explain a load_model2024() call.",
        ):
            with self.subTest(question=question):
                self.assertEqual(named_paths(question, paths, authors=True),
                                 [])

    def test_repeated_word_does_not_validate_a_qualified_possessive(self):
        # The standalone word supplies a candidate, but only its qualified
        # occurrence is possessive. Neither establishes an author name.
        paths = [Path("docs/model_review.md")]
        for question in (
            "The model is loaded. Explain package.Model's output.",
            "The model is loaded. Explain package.model report.",
            "The model is loaded. Explain model report_errors.",
        ):
            with self.subTest(question=question):
                self.assertEqual(named_paths(question, paths, authors=True),
                                 [])

    def test_capitalized_possessives_keep_the_original_spelling(self):
        smith = Path("papers/smith_review.pdf")
        mcdonald = Path("papers/mcdonald_review.pdf")
        paths = [smith, mcdonald, Path("scripts/smith_analysis.py")]
        for question, expected in (
            ("Summarize Smith's findings.", [smith]),
            ("Summarize SMITH's findings.", [smith]),
            ("Summarize SMITH'S findings.", [smith]),
            ("Summarize McDonald's findings.", [mcdonald]),
            ("Summarize McDonald\u2019s findings.", [mcdonald]),
            ("summarize smith's review.", [smith]),
            ("Summarize smith's findings.", []),
        ):
            with self.subTest(question=question):
                self.assertEqual(named_paths(question, paths, authors=True),
                                 expected)

    def test_explicit_names_and_author_year_punctuation(self):
        smith = Path("papers/smith2020.pdf")
        lee = Path("papers/lee25networks.pdf")
        module = Path("src/model2024_loader.py")
        notebook = Path("notebooks/smith2020_analysis.ipynb")
        paths = [smith, lee, module, notebook]
        for question, expected in (
            ("According to Smith et al. (2020), what changed?", [smith]),
            ("Explain Smith.", [smith]),
            ("Compare the results in lee25.", [lee]),
            ("Explain the lee25 paper.", [lee]),
            ("Summarize smith2020.pdf.", [smith]),
            ("Explain model2024_loader.py.", [module]),
            ("Read notebooks/smith2020_analysis.ipynb.", [notebook]),
        ):
            with self.subTest(question=question):
                self.assertEqual(named_paths(question, paths, authors=True),
                                 expected)
        for question, expected in (
            ("Summarize Smith's paper.", []),
            ("Summarize smith2020.pdf.", [smith]),
            ("Explain model2024_loader.py.", [module]),
            ("Explain `model2024_loader`.", [module]),
            ("Read smith2020_analysis.ipynb.", [notebook]),
        ):
            with self.subTest(question=question):
                self.assertEqual(named_paths(question, paths, authors=False),
                                 expected)


if __name__ == "__main__":
    unittest.main()
