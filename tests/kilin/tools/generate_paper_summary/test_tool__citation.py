"""Test how a report cites its paper from the metadata of a PDF.

The model never writes this line. What the file does not say is left out,
and a file without a title is cited by its name.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from pypdf import PdfWriter

from kilin.tools.generate_paper_summary import paper_citation
from kilin.tools.generate_paper_summary.tool import _author
from tests.kilin.tools._shared._support import chunk

NAME = Path("smith2020.pdf")
TITLE = "A Study of Cells"


def _pdf(**metadata: str) -> bytes:
    """Return a PDF of one empty page.

    Parameters
    ----------
    **metadata
        Its metadata, such as ``Title``.

    Returns
    -------
    bytes
        The file.

    """

    writer = PdfWriter()
    writer.add_blank_page(width=72, height=72)
    writer.add_metadata({f"/{key}": text for key, text in metadata.items()})
    file = BytesIO()
    writer.write(file)
    return file.getvalue()


class TestCitation(unittest.TestCase):

    def _cite(self, first_page: str, **metadata) -> str:
        """Cite a PDF with the given first page.

        Parameters
        ----------
        first_page: str
            Text of the first passage.
        **metadata
            Metadata of the file.

        Returns
        -------
        str
            The citation.

        """

        return paper_citation(
            None, (chunk("a", first_page, path="smith2020.pdf"),),
            name=NAME, original=_pdf(**metadata),
        )

    def test_authors_title_and_publication(self) -> None:
        first = ("A Study of Cells\nJane A. Smith, Bo Berg\n"
                 "https://doi.org/10.1038/abc-1.\nPublished: 3 May 2020")
        for author, start in (
            ("Jane A. Smith; Bo Berg", "Smith, J. A. et al. "),
            ("Jane A. Smith and Bo Berg", "Smith, J. A. et al. "),
            ("Jane A. Smith", "Smith, J. A. et al. "),
            ("The Cell Team", "The Cell Team. "),
            ("", ""),
        ):
            with self.subTest(author=author):
                self.assertEqual(
                    self._cite(first, Title=f" {TITLE}. ", Author=author),
                    f"{start}{TITLE}. https://doi.org/10.1038/abc-1 "
                    "(2020).",
                )

    def test_what_the_first_page_does_not_say(self) -> None:
        self.assertEqual(
            self._cite("Cells\nJane Smith\n", Title=TITLE,
                       Author="Jane Smith"),
            f"Smith, J. {TITLE}.",
        )
        self.assertEqual(
            self._cite("Cells (2019)", Title=TITLE, Author="J. Smith"),
            f"Smith, J. {TITLE}. (2019).",
        )

    def test_file_without_a_usable_title(self) -> None:
        for metadata in ({}, {"Title": "main.tex"}, {"Author": "J. Smith"}):
            with self.subTest(metadata=metadata):
                citation = self._cite("A Study", **metadata)
                self.assertTrue(citation.startswith("smith2020.pdf ("))
        self.assertTrue(paper_citation(
            None, (), name=NAME, original=b"no PDF"
        ).startswith("smith2020.pdf ("))

    def test_file_on_disk(self) -> None:
        with TemporaryDirectory() as folder:
            file = Path(folder) / NAME
            file.write_bytes(_pdf(Title=TITLE, Author="J. Smith"))
            self.assertEqual(paper_citation(file, ()), f"Smith, J. {TITLE}.")
            text = Path(folder) / "notes.md"
            text.write_text(TITLE, encoding="utf-8")
            self.assertTrue(
                paper_citation(text, ()).startswith("notes.md (")
            )
        self.assertTrue(
            paper_citation(file, ()).startswith("smith2020.pdf (")
        )
        self.assertNotIn("None", paper_citation(None, ()))

    def test_names(self) -> None:
        for name, parts in (
            ("Jane A. Smith", ("Smith", "J. A.")),
            ("Jean-Paul Marat", ("Marat", "J.-P.")),
            ("Plato", ("Plato", "")),
            ("The XYZ Team", ("The XYZ Team", "")),
            ("Smith Lab 2", ("Smith Lab 2", "")),
            ("One Two Three Four Five", ("One Two Three Four Five", "")),
        ):
            with self.subTest(name=name):
                self.assertEqual(_author(name), parts)


if __name__ == "__main__":
    unittest.main()
