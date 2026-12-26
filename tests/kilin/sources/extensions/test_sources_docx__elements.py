"""Check that Word files are read as Word shows them.

In the XML of a Word file, other elements can stand around text: citations of
reference managers, changes that wait to be accepted, cross-references. The
tests write such elements into the body of a new document.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

try:
    from docx import Document
    from docx.oxml import parse_xml
    from docx.oxml.ns import nsdecls
    from kilin.sources.extensions import sources_docx
except ModuleNotFoundError as error:
    if error.name not in {"docx", "lxml"}:
        raise
    sources_docx = None

CHANGE = 'w:id="1" w:author="A. Author"'


def _run(text: str) -> str:
    """Return a run, the element that holds text."""

    return f'<w:r><w:t xml:space="preserve">{text}</w:t></w:r>'


def _around(name: str, content: str, attributes: str = "") -> str:
    """Return an element with content inside."""

    return f"<w:{name} {attributes}>{content}</w:{name}>"


def _control(content: str, properties: str = "") -> str:
    """Return a content control around content of any kind."""

    return _around("sdt", _around("sdtPr", properties)
                   + _around("sdtContent", content))


def _paragraph(*content: str) -> str:
    """Return a paragraph of runs and of elements around runs."""

    return _around("p", "".join(content))


@unittest.skipIf(sources_docx is None, "Optional Word reader unavailable")
class TestShownText(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "notes.docx"

    def _read(self, *blocks: str) -> str:
        """Read a document with these blocks as its body."""

        document = Document()
        body = document.element.body
        for block in parse_xml(
            f"<w:body {nsdecls('w')}>{''.join(blocks)}</w:body>"
        ):
            body.insert(len(body) - 1, block)
        document.save(str(self.path))
        return sources_docx.read_source_file(
            self.path, Path("notes.docx")
        ).text

    def test_text_is_read_whatever_stands_around_it(self) -> None:
        citation = _run("(Smith 2020)")
        for name, shown in (
            ("a citation in a content control", _control(citation)),
            ("inserted text", _around("ins", citation, CHANGE)),
            ("text moved here", _around("moveTo", citation, CHANGE)),
            ("a cross-reference",
             _around("fldSimple", citation, 'w:instr=" REF smith "')),
            ("tags", _around("smartTag", _around(
                "customXml", citation, 'w:element="b"'), 'w:element="a"')),
            ("the direction of writing",
             _around("dir", _around("bdo", citation))),
            ("a link", _around("hyperlink", _control(citation))),
            ("changes inside a control",
             _control(_around("ins", _control(citation), CHANGE))),
            ("nothing", citation),
        ):
            with self.subTest(name=name):
                self.assertEqual(self._read(_paragraph(
                    _run("Dyes bleach "), shown, _run("."),
                )), "Dyes bleach (Smith 2020).\n")

    def test_text_that_was_deleted_or_moved_away_is_left_out(self) -> None:
        deleted = "<w:r><w:delText>three</w:delText></w:r>"
        self.assertEqual(self._read(
            _paragraph(
                _run("Wait "), _around("del", deleted, CHANGE),
                _around("ins", _run("two"), CHANGE), _run(" hours."),
            ),
            _paragraph(_around("moveFrom", _run("Then rinse."), CHANGE)),
            _paragraph(_run("Dry it. "),
                       _around("moveTo", _run("Then rinse."), CHANGE)),
            _paragraph(_control(_around("del", deleted, CHANGE))),
        ), "Wait two hours.\n\nDry it. Then rinse.\n")

    def test_paragraphs_rows_and_cells_in_content_controls(self) -> None:
        def cell(text: str) -> str:
            return _around("tc", _paragraph(_run(text)))

        self.assertEqual(self._read(
            _paragraph(_run("References")),
            _control(_paragraph(_run("1. Smith J. (2020) Dyes."))
                     + _paragraph(_run("2. Lee K. (2021) Light."))),
            _around("tbl", "<w:tblPr/><w:tblGrid><w:gridCol/><w:gridCol/>"
                    "</w:tblGrid>"
                    + _around("tr", cell("Dye") + _control(cell("Dose")))
                    + _control(_around("tr", cell("Red") + cell("5 mg")))),
        ), "References\n\n1. Smith J. (2020) Dyes.\n\n"
           "2. Lee K. (2021) Light.\n\nDye | Dose\nRed | 5 mg\n")

    def test_prompts_and_the_table_of_contents_are_left_out(self) -> None:
        contents = '<w:docPartObj><w:docPartGallery w:val="{}"/>' \
                   "</w:docPartObj>"
        self.assertEqual(self._read(
            _control(_paragraph(_run("1 Methods 3")),
                     contents.format("Table of Contents")),
            _paragraph(_run("Name: "), _control(
                _run("Click or tap here to enter text."),
                "<w:showingPlcHdr/>",
            )),
            _control(_paragraph(_run("Smith J. (2020) Dyes.")),
                     contents.format("Bibliographies")),
        ), "Name:\n\nSmith J. (2020) Dyes.\n")

    def test_a_field_gives_the_text_it_shows(self) -> None:
        def mark(kind: str) -> str:
            return f'<w:r><w:fldChar w:fldCharType="{kind}"/></w:r>'

        self.assertEqual(self._read(_paragraph(
            _run("Dyes bleach "), mark("begin"),
            "<w:r><w:instrText>ADDIN ZOTERO_ITEM {}</w:instrText></w:r>",
            mark("separate"), _run("[1]"), mark("end"), _run("."),
        )), "Dyes bleach [1].\n")


if __name__ == "__main__":
    unittest.main()
