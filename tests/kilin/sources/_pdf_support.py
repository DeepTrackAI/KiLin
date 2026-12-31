"""Small PDFs with invented text for the tests of the PDF reader.

A test writes down what stands where on a page. So a reader of the test sees
the page, and no package is needed that makes PDFs.

"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import math


@dataclass(frozen=True)
class Font:
    """A font as a PDF describes it.

    Attributes
    ----------
    name: str
        Its name, with or without the six letters of a subset.
    names: Mapping[int, str], optional
        Names of single characters by their code. Defaults to none.
    unicode: Mapping[int, str], optional
        What the PDF says that a code means. Defaults to nothing.
    encoding: str | None, optional
        The signs of all other codes. None leaves them to the font. With
        ``"Identity-H"``, a code has two bytes and only counts the characters
        of a large font. Defaults to ``"WinAnsiEncoding"``.
    file: bytes, optional
        Beginning of the file of the font. Defaults to none.
    widths: Mapping[int, int], optional
        Widths of single characters by their code, in thousandths of its size.
        All others have 500. They count for all fonts except Helvetica, whose
        widths every reader knows. Defaults to none.
    lowest, highest: int, optional
        The lowest and highest points of its characters, in thousandths of
        its size. They count for all fonts except Helvetica. Default to
        ``-250`` and ``750``.

    """

    name: str = "Helvetica"
    names: Mapping[int, str] = field(default_factory=dict)
    unicode: Mapping[int, str] = field(default_factory=dict)
    encoding: str | None = "WinAnsiEncoding"
    file: bytes = b""
    widths: Mapping[int, int] = field(default_factory=dict)
    lowest: int = -250
    highest: int = 750


@dataclass(frozen=True)
class Page:
    """What is printed on a page. Its lower left corner is (0, 0).

    Attributes
    ----------
    words: Sequence[tuple], optional
        Words, ``(x, y, text)`` or ``(x, y, text, size, font, direction,
        lean)`` with the number of the font. The size is 10 if it is left out,
        and a direction of 90 is from below to above. Letters that lean look
        like italic ones, for instance with 0.3. A text can be the codes
        themselves, as bytes. Defaults to none.
    shapes: Sequence[tuple], optional
        Lines, ``(x0, y0, x1, y1)``, and shaded areas, ``(x0, y0, x1, y1,
        gray)``. Defaults to none.
    figure: Sequence[tuple], optional
        Words in a figure that lies on the page. Defaults to none.
    frame: tuple[int, int, int, int], optional
        Left, lower, right and upper end of what this figure shows. Defaults
        to the whole page.
    moved: tuple[int, int], optional
        How far the page moves this figure to the right, and the figure itself
        moves up. Defaults to ``(0, 0)``.
    visible: tuple[int, int, int, int], optional
        Left, lower, right and upper end of the part that a reader sees.
        Defaults to the whole page.
    turned: int, optional
        How far a reader has to turn the page to the right, in degrees.
        Defaults to 0.
    scanned: Sequence[tuple], optional
        Words that are not printed, as behind the picture of a scan. Defaults
        to none.

    """

    words: Sequence[tuple] = ()
    shapes: Sequence[tuple] = ()
    figure: Sequence[tuple] = ()
    frame: tuple[int, int, int, int] = (0, 0, 612, 792)
    moved: tuple[int, int] = (0, 0)
    visible: tuple[int, int, int, int] = (0, 0, 612, 792)
    turned: int = 0
    scanned: Sequence[tuple] = ()


def make_pdf(*pages: Page, fonts: Sequence[Font] = (Font(),)) -> bytes:
    """Write a PDF.

    Parameters
    ----------
    *pages: Page
        Its pages, of the size "letter".
    fonts: Sequence[Font], optional
        Its fonts. Defaults to Helvetica alone.

    Returns
    -------
    bytes
        The content of the file.

    """

    objects = {1: b"<</Type/Catalog/Pages 2 0 R>>"}
    places = []
    for number, font in enumerate(fonts):
        objects |= _font_objects(font, 10 + 10 * number)
        places.append(f"/F{number} {10 + 10 * number} 0 R")
    kids = []
    for number, page in enumerate(pages):
        first = 1000 + 10 * number
        kids.append(f"{first} 0 R")
        used = f"/Resources<</Font<<{''.join(places)}>>"
        objects[first] = (
            f"<</Type/Page/Parent 2 0 R/MediaBox[0 0 612 792]{used}"
            f"/XObject<</Figure {first + 2} 0 R>>>>/Contents {first + 1} 0 R"
            f"/CropBox[{' '.join(map(str, page.visible))}]"
            f"/Rotate {page.turned}>>"
        ).encode()
        objects[first + 1] = _stream(_drawn(page))
        objects[first + 2] = _stream(
            _printed(page.figure),
            f"/Type/XObject/Subtype/Form/BBox[{' '.join(map(str, page.frame))}"
            f"]/Matrix[1 0 0 1 0 {page.moved[1]}]{used}>>",
        )
    objects[2] = (
        f"<</Type/Pages/Kids[{' '.join(kids)}]/Count {len(kids)}>>".encode()
    )

    data = b"%PDF-1.4\n"
    table = [b"0 1\n0000000000 65535 f \n"]
    for number in sorted(objects):
        table.append(b"%d 1\n%010d 00000 n \n" % (number, len(data)))
        data += b"%d 0 obj\n%b\nendobj\n" % (number, objects[number])
    return data + b"xref\n%btrailer\n<</Size %d/Root 1 0 R>>\n" % (
        b"".join(table), max(objects) + 1,
    ) + b"startxref\n%d\n%%%%EOF\n" % len(data)


def page_text(page: Iterable) -> str:
    """Return what ``pdfminer.six`` finds on a page.

    Parameters
    ----------
    page: Iterable
        Page of ``read_pages``.

    Returns
    -------
    str
        Its text boxes in reading order, with an empty line behind each.

    """

    return "".join(
        f"{item.get_text()}\n" for item in page
        if hasattr(item, "get_writing_mode")
    )


def _drawn(page: Page) -> bytes:
    """Write the commands that draw a page.

    Parameters
    ----------
    page: Page
        What is on it.

    Returns
    -------
    bytes
        The content stream.

    """

    parts = []
    for x0, y0, x1, y1, *gray in page.shapes:
        if gray:
            parts.append(f"{gray[0]} g {x0} {y0} {x1 - x0} {y1 - y0} re f 0 g")
        else:
            parts.append(f"{x0} {y0} m {x1} {y1} l S")
    if page.figure:
        parts.append(f"q 1 0 0 1 {page.moved[0]} 0 cm /Figure Do Q")
    parts = ["\n".join(parts).encode(), _printed(page.words)]
    return b"\n".join([*parts, b"3 Tr", _printed(page.scanned)])


def _printed(words: Sequence[tuple]) -> bytes:
    """Write the commands that print words.

    Parameters
    ----------
    words: Sequence[tuple]
        The words, as ``Page`` has them.

    Returns
    -------
    bytes
        The commands.

    """

    parts = []
    for x, y, text, *more in words:
        size, font, direction, lean = (*more, *(10, 0, 0, 0)[len(more):])
        codes = text.encode("cp1252") if isinstance(text, str) else text
        angle = math.radians(direction)
        across, up = round(math.cos(angle), 6), round(math.sin(angle), 6)
        parts.append(
            f"BT /F{font} {size} Tf {across} {up} {lean * across - up}"
            f" {lean * up + across} {x} {y} Tm <{codes.hex()}> Tj ET"
        )
    return "\n".join(parts).encode()


def _font_objects(font: Font, number: int) -> dict[int, bytes]:
    """Write a font with what the PDF says about its characters.

    Parameters
    ----------
    font: Font
        The font.
    number: int
        Number of its first object.

    Returns
    -------
    dict[int, bytes]
        The objects by their numbers.

    """

    objects = {}
    large = font.encoding == "Identity-H"
    text = f"<</Type/Font/BaseFont/{font.name}/Subtype"
    if large:
        text += "/Type0/Encoding/Identity-H/DescendantFonts[<</Type/Font"
        text += f"/BaseFont/{font.name}/Subtype/CIDFontType2/W[0 255 500]"
        text += "/CIDSystemInfo<</Registry(Adobe)/Ordering(Identity)"
        text += f"/Supplement 0>>/FontDescriptor {number + 1} 0 R>>]"
    else:
        text += "/Type1"
        names = "".join(f" {code}/{name}" for code, name in font.names.items())
        if names or font.encoding:
            base = f"/BaseEncoding/{font.encoding}" if font.encoding else ""
            text += f"/Encoding<</Type/Encoding{base}/Differences[{names}]>>"
    if font.name != "Helvetica":
        # A reader only knows the widths of a few fonts by itself.
        if not large:
            widths = [str(font.widths.get(code, 500)) for code in range(256)]
            text += f"/FirstChar 0/LastChar 255/Widths[{' '.join(widths)}]"
            text += f"/FontDescriptor {number + 1} 0 R"
        file = f"/FontFile {number + 3} 0 R" if font.file else ""
        objects[number + 1] = (
            f"<</Type/FontDescriptor/FontName/{font.name}/Flags 4{file}"
            f"/Ascent {font.highest}/Descent {font.lowest}/ItalicAngle 0"
            f"/FontBBox[0 {font.lowest} 500 {font.highest}]>>"
        ).encode()
        if font.file:
            objects[number + 3] = _stream(
                font.file, f"/Length1 {len(font.file)}",
            )
    if font.unicode:
        text += f"/ToUnicode {number + 2} 0 R"
        digits = 4 if large else 2
        pairs = "".join(
            f"<{code:0{digits}x}> <{sign.encode('utf-16-be').hex()}>\n"
            for code, sign in font.unicode.items()
        )
        objects[number + 2] = _stream((
            f"begincmap\n1 begincodespacerange\n<{'0' * digits}>"
            f" <{'F' * digits}>\nendcodespacerange\n"
            f"{len(font.unicode)} beginbfchar\n{pairs}endbfchar\nendcmap\n"
        ).encode())
    objects[number] = f"{text}>>".encode()
    return objects


def _stream(content: bytes, more: str = "") -> bytes:
    """Write an object that holds content.

    Parameters
    ----------
    content: bytes
        The commands of a page, a table of characters, or a font.
    more: str, optional
        What else to say about it. Defaults to nothing.

    Returns
    -------
    bytes
        The object.

    """

    return b"<</Length %d%b>>stream\n%b\nendstream" % (
        len(content), more.encode(), content,
    )
