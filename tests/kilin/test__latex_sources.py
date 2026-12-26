"""Check which bibliographies a LaTeX file names, and which files they are."""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import unittest

from kilin._latex_sources import (
    bibliography_names, discovery_text, resolve_companion,
)


class TestLatexSourceNames(unittest.TestCase):

    def test_literal_names_and_examples(self):
        text = r"""% \bibliography{ignored}
\addbibresource[location=local]{refs.bib}
\begin{verbatim}
\bibliography{example}
\end{verbatim}
\verb|\bibliography{inline}|
\\bibliography{escaped}
\bibliography{first, second, }
\newcommand{\mybib}{\bibliography{nested}}
\texttt{\bibliography{example}}
\\% \bibliography{comment_after_linebreak}
\addbibresource{\macro}
"""
        self.assertEqual(bibliography_names(discovery_text(text),
                                           top_level_only=True),
                         ("refs.bib", "first", "second", r"\macro"))

    def test_relative_resolution_is_selection_only(self):
        paper = Path("papers/draft.tex")
        local = Path("papers/refs.bib")
        other = Path("other/refs.bib")
        shared = Path("shared/refs.bib")
        selected = {local, other, shared}
        self.assertEqual(resolve_companion("refs", paper, selected),
                         (local, ""))
        self.assertEqual(resolve_companion("../shared/refs", paper,
                                           selected), (shared, ""))
        self.assertIn("ambiguous", resolve_companion(
            "refs", paper, {other, shared})[1])
        self.assertEqual(resolve_companion("refs", paper, {other}),
                         (other, ""))
        for name in ("./refs", "../missing/refs", "../../refs",
                     "/refs", "C:/refs", "https://host/refs", r"\macro",
                     ".", "..", "\x00refs"):
            with self.subTest(name=name):
                self.assertIsNone(resolve_companion(
                    name, paper, {other})[0])


if __name__ == "__main__":
    unittest.main()
