"""Check that Word files are read as Word shows them.

In the XML of a Word file, other elements can stand around text: citations of
reference managers, changes that wait to be accepted, cross-references. Notes
stand in a part of their own. The tests write such elements into a new
document.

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
    from docx.opc.constants import RELATIONSHIP_TYPE
    from docx.opc.packuri import PackURI
    from docx.opc.part import Part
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


class _WordFile(unittest.TestCase):

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "notes.docx"

    def _read(self, *blocks: str, **notes: str) -> str:
        """Read a document with these blocks as its body.

        ``footnotes`` and ``endnotes`` are the contents of those parts.

        """

        document = Document()
        body = document.element.body
        for block in parse_xml(
            f"<w:body {nsdecls('w')}>{''.join(blocks)}</w:body>"
        ):
            body.insert(len(body) - 1, block)
        for name, content in notes.items():
            document.part.relate_to(Part(
                PackURI(f"/word/{name}.xml"),
                "application/vnd.openxmlformats-officedocument."
                f"wordprocessingml.{name}+xml",
                _around(name, content, nsdecls("w")).encode("utf-8"),
                document.part.package,
            ), getattr(RELATIONSHIP_TYPE, name.upper()))
        document.save(str(self.path))
        return sources_docx.read_source_file(
            self.path, Path("notes.docx")
        ).text


@unittest.skipIf(sources_docx is None, "Optional Word reader unavailable")
class TestShownText(_WordFile):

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

    def test_symbols_are_read_as_characters(self) -> None:
        def symbol(code: str, font: str = "Symbol") -> str:
            return ("<w:r><w:rPr/>"
                    f'<w:sym w:font="{font}" w:char="{code}"/></w:r>')

        font = '<w:rPr><w:rFonts w:ascii="Symbol" w:hAnsi="Symbol"/></w:rPr>'
        self.assertEqual(self._read(
            _paragraph(
                _run("A force of 5 "), symbol("F06D"), _run("N at 20 "),
                symbol("F0B0"), _run("C, "), symbol("61"),
                f"<w:r>{font}<w:t> \uf0a3 </w:t></w:r>", _run("0.05"),
            ),
            # Another font gives the character itself, or only a picture.
            _paragraph(symbol("00E9", "Arial"), symbol("?", "Arial"),
                       _run("t"), symbol("E9", "Arial"),
                       symbol("F04A", "Wingdings"), symbol("F0FF")),
            # Codes that are no characters, as in a damaged file.
            _paragraph(*(symbol(code, "Arial") for code in (
                "0", "1F", "-5", "D800", "110000",
            )), _run("Methods")),
        ), "A force of 5 µN at 20 °C, α ≤ 0.05\n\nété\n\nMethods\n")

    def test_the_signs_of_the_font_symbol(self) -> None:
        signs = "".join(
            f'<w:sym w:font="Symbol" w:char="F0{code}"/>'
            for code in ("61 62 67 64 44 53 57 "
                         "B1 B3 B4 B9 BB A5 AE CE D6 E5 F2").split()
        )
        self.assertEqual(self._read(_paragraph(_around("r", signs))),
                         "αβγδΔΣΩ±≥×≠≈∞→∈√∑∫\n")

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

    def test_a_file_without_its_usual_elements_is_refused(self) -> None:
        refused = self.assertRaisesRegex(
            ValueError, "Cannot read Word file.*notes.docx"
        )
        document = Document()
        document.element.remove(document.element.body)
        document.save(str(self.path))
        with refused:
            sources_docx.read_source_file(self.path, Path("notes.docx"))

        # A style without a name.
        style = _around("pPr", _around("pStyle", ""))
        with refused:
            self._read(_paragraph(style, _run("Dyes bleach.")))

    def test_a_field_gives_the_text_it_shows(self) -> None:
        def mark(kind: str) -> str:
            return f'<w:r><w:fldChar w:fldCharType="{kind}"/></w:r>'

        self.assertEqual(self._read(_paragraph(
            _run("Dyes bleach "), mark("begin"),
            "<w:r><w:instrText>ADDIN ZOTERO_ITEM {}</w:instrText></w:r>",
            mark("separate"), _run("[1]"), mark("end"), _run("."),
        )), "Dyes bleach [1].\n")


def _mark(
    identifier: int, kind: str = "footnote", attributes: str = "",
) -> str:
    """Return the mark of a note in the text."""

    return f'<w:r><w:{kind}Reference w:id="{identifier}" {attributes}/></w:r>'


def _note(identifier: int, *paragraphs: str, kind: str = "footnote") -> str:
    """Return a note of some paragraphs."""

    return _around(kind, "".join(paragraphs), f'w:id="{identifier}"')


@unittest.skipIf(sources_docx is None, "Optional Word reader unavailable")
class TestNotes(_WordFile):

    def test_notes_stand_below_the_block_with_their_mark(self) -> None:
        def cell(*content: str) -> str:
            return _around("tc", _paragraph(*content))

        separator = '<w:footnote w:type="separator" w:id="-1"><w:p><w:r>' \
                    "<w:separator/></w:r></w:p></w:footnote>"
        text = self._read(
            _paragraph('<w:pPr><w:pStyle w:val="Heading1"/></w:pPr>',
                       _run("Dyes"), _mark(1)),
            _paragraph(_run("They bleach."), _mark(4, "endnote"), _mark(2),
                       _run(" Always.")),
            _around("tbl", "<w:tblPr/><w:tblGrid><w:gridCol/><w:gridCol/>"
                    "</w:tblGrid>" + _around(
                        "tr", cell(_run("Red"), _mark(3)) + cell(_run("5"))
                    ) + _around("tr", cell(_run("Blue")) + cell(_run("9")))),
            _paragraph(_run("The end.")),
            footnotes=separator + "".join(
                _note(number, _paragraph(_run(f" Text {number}.")))
                for number in (3, 1, 2)
            ),
            endnotes=_note(4, _paragraph(_run("Text 4.")), kind="endnote"),
        )
        self.assertEqual(text.split("\n\n"), [
            "# Dyes", "Footnote 1: Text 1.",
            "They bleach. Always.", "Endnote 1: Text 4.",
            "Footnote 2: Text 2.",
            "Red | 5\nBlue | 9", "Footnote 3: Text 3.",
            "The end.\n",
        ])

    def test_the_text_of_a_note_is_read_like_the_body(self) -> None:
        self.assertEqual(self._read(
            _paragraph(_run("Dyes bleach."), _mark(1)),
            footnotes=_note(1, _paragraph(
                _run("See "), _control(_run("(Smith 2020)")),
                _around("ins", _run(", p. 5"), CHANGE),
                _around("moveFrom", _run(", p. 6"), CHANGE), _run(": 2 "),
                '<w:r><w:sym w:font="Symbol" w:char="F06D"/></w:r>',
                _run("m."),
            ), _paragraph(), _paragraph(_run("# Not a heading."))),
        ), "Dyes bleach.\n\n"
           "Footnote 1: See (Smith 2020), p. 5: 2 µm. # Not a heading.\n")

    def test_only_shown_marks_of_word_are_counted(self) -> None:
        self.assertEqual(self._read(
            _paragraph(
                _run("One"), _around("del", _mark(1), CHANGE),
                _mark(2, attributes='w:customMarkFollows="1"'), _run("*"),
                _mark(3), _mark(9), _mark(4),
            ),
            footnotes="".join(_note(number, _paragraph(_run(text)))
                              for number, text in (
                (1, "Deleted."), (2, "* Own mark."), (3, "First."),
                (4, "Third."),
            )),
        ), "One*\n\nFootnote: * Own mark.\n\nFootnote 1: First.\n\n"
           "Footnote 3: Third.\n")

    def test_other_ways_of_counting_give_no_numbers(self) -> None:
        for rule, label in (
            ("", "Footnote 1"),
            ('<w:numRestart w:val="continuous"/>', "Footnote 1"),
            ('<w:numRestart w:val="eachPage"/>', "Footnote"),
            ('<w:numRestart w:val="eachSect"/>', "Footnote"),
            ('<w:numStart w:val="4"/>', "Footnote"),
        ):
            with self.subTest(rule=rule):
                section = _around("sectPr", _around("footnotePr", rule))
                self.assertEqual(self._read(
                    _paragraph(_around("pPr", section), _run("One"),
                               _mark(1)),
                    footnotes=_note(1, _paragraph(_run("Text."))),
                ), f"One\n\n{label}: Text.\n")


if __name__ == "__main__":
    unittest.main()
