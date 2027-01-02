"""Check whole files as the tool reads them in a project, without a model.

The other tests of this folder give the text of a document. Here it comes out
of a PDF, with its page breaks, line ends and headings. ``paper.pdf`` is an
invented paper of two pages. It has a bold abstract line, numbered sections,
a figure caption with panels, the noun "analyses", two acronyms that need
later letters of a word, a URL and the name of a script. Every name in it is
fictional.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from pathlib import Path
import unittest

from kilin.repository import scan_repository
from kilin.sources import SourceFile, read_repository_files
from kilin.sources._extraction import PdfPageExtraction
from kilin.tools.writing_check._checks import check_document
from kilin.tools.writing_check._document import (
    Document, _read_pdf_document, read_document,
)
from kilin.tools.writing_check._scope import Scope, choose_scope

_INVENTED = Path(__file__).with_name("fixtures")
_ARTICLES = Path(__file__).parents[3] / "fixtures" / "pdfs"


def _read_pdf(folder: Path, name: str) -> Document:
    """Read one PDF of a folder as a project does."""
    extracted, = read_repository_files(scan_repository(
        folder, extensions=(".pdf",), include_paths=(name,),
        max_file_bytes=10_000_000))
    # A project keeps a record of every page. Its text has all page breaks.
    pages = tuple(PdfPageExtraction(number, "native") for number in
                  range(1, extracted.text.count("\f") + 2))
    return _read_pdf_document(SourceFile(extracted.path, extracted.text,
                                         pages))


class TestFiles(unittest.TestCase):

    def _part(self, question: str, document: Document) -> str:
        scope = choose_scope(question, document)
        self.assertIsInstance(scope, Scope)
        return scope.label

    def test_sections_of_a_pdf(self):
        paper = _read_pdf(_INVENTED, "paper.pdf")
        self.assertEqual(
            [f"{section.number} {section.title}".strip()
             for section in paper.sections],
            ["Abstract", "1 Introduction", "2 Methods", "2.1 Data analysis",
             "3 Results", "4 Discussion"])
        self.assertTrue(self._part(
            "Check the grammar of the abstract of paper.pdf",
            paper).startswith("the abstract"))
        self.assertEqual(self._part(
            "Check the grammar of section 2.1 of paper.pdf", paper),
            "section 2.1 Data analysis")

    def test_sections_of_a_published_article(self):
        article = _read_pdf(_ARTICLES, "tiunn26braph2.pdf")
        self.assertEqual(self._part(
            "Check the grammar of section 2 of tiunn26braph2.pdf", article),
            "section 2 Motivation and significance")

    def test_nothing_is_wrong_in_the_invented_paper(self):
        # Five findings here were wrong before they were corrected.
        findings, undefined, _ = check_document(
            _read_pdf(_INVENTED, "paper.pdf"))
        self.assertEqual([(found.check, found.original, found.reason)
                          for found in findings], [])
        self.assertEqual(undefined, [])

    def test_mistake_in_a_figure_caption_is_found(self):
        findings, _, _ = check_document(read_document(Path("draft.tex"), (
            "\\documentclass{article}\n\\begin{document}\n"
            "\\section{Results}\nThe mean speed grew in every channel.\n\n"
            "\\begin{figure}\n\\centering\n"
            "\\caption{Mean speed of the the particles in each channel.}\n"
            "\\label{fig:speed}\n\\end{figure}\n\\end{document}\n")))
        self.assertEqual([(found.check, found.original)
                          for found in findings],
                         [("repeated word", "the the")])


if __name__ == "__main__":
    unittest.main()
