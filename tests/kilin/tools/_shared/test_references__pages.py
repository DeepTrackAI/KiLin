"""Test the heads and feet of the pages that a reference list stands on.

They repeat on each page, and they can look like a reference.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import replace
import unittest

from kilin.sources._extraction import PdfPageExtraction
from kilin.tools._shared.references import (
    ReferenceList,
    joined_text,
    reference_lists,
)
from tests.kilin.tools._shared._pdf_support import pdf_chunk
from tests.kilin.tools._shared._references_support import LAYOUT, NAMES


WORKS = [
    f"{name}, R. ({2010 + index}). Kites of the north and their strings. J. "
    f"Wind, {index}, {index}0–{index}9."
    for index, name in enumerate(NAMES[:8], start=1)
]
TEXT = "Kites fly well (Abel, 2011).\nTheir strings are long (Brook, 2012)."


def _read(*pages: str) -> list[ReferenceList]:
    """Return the lists of a PDF with these pages.

    Parameters
    ----------
    *pages: str
        The text of each page.

    Returns
    -------
    list[ReferenceList]
        Its reference lists.

    """

    return reference_lists([
        replace(pdf_chunk(f"p{number}", text, page=number),
                pdf_extraction=PdfPageExtraction(number, "native"))
        for number, text in enumerate(pages, start=1)], LAYOUT)


def _lines(lines: Iterable[str]) -> str:
    """Return lines as one text.

    Parameters
    ----------
    lines: Iterable[str]
        The lines.

    Returns
    -------
    str
        The text.

    """

    return "\n".join(lines)


class TestHeadsAndFeet(unittest.TestCase):

    def test_head_that_looks_like_a_reference(self) -> None:
        for head, foot in (
            ("Abel, R., & Brook, M. (2019). Kites in the wind. {}", ""),
            ("{} Abel, R. (2019). Kites in the wind.", "Wind Studies | {}"),
            ("", "Cole, S. (2018) The Office of Kites, page {}"),
            ("Kites in the wind, Skagen 2019", "Abel, R. 2019"),
        ):
            # The first page has the title of the paper, and no head.
            pages = ["Kites of the north", *(
                _lines(filter(None, (
                    head.format(number), part, foot.format(number))))
                for number, part in enumerate((
                    TEXT, _lines(("References", *WORKS[:3])),
                    _lines(WORKS[3:6]), _lines(WORKS[6:])), start=8))]
            with self.subTest(head=head, foot=foot):
                (found,) = _read(*pages)
                self.assertEqual(
                    [entry.text for entry in found.entries], WORKS)
                self.assertEqual(
                    joined_text(found.body).split(),
                    ["Kites", "of", "the", "north", *TEXT.split()])

    def test_line_on_a_few_pages(self) -> None:
        """It is a head of two pages only if the paper has no more."""

        line = "Cole, S. (2018). The office of kites. J. Wind, 9, 1–2."
        pages = (TEXT, _lines(("References", *WORKS[:3], line)),
                 _lines((line, *WORKS[3:])))
        (found,) = _read(*pages)
        self.assertEqual(sum(
            entry.text == line for entry in found.entries), 2)
        (found,) = _read(*pages[1:])
        self.assertEqual([entry.text for entry in found.entries], WORKS)

    def test_numbers_that_do_not_count_the_pages(self) -> None:
        """References can have the same words, and another number, there."""

        for end in ("[PubMed: {}]", "Journal of the Wind, {}."):
            works = [f"{work}\n{end.format(18723035 + 7 * number)}"
                     for number, work in enumerate(WORKS)]
            with self.subTest(end=end):
                (found,) = _read(
                    TEXT, _lines(("References", *works[:2])),
                    *map(_lines, (works[2:4], works[4:6], works[6:])))
                self.assertEqual(
                    [entry.text for entry in found.entries],
                    [" ".join(work.split()) for work in works])

    def test_heading_on_each_page_of_the_list(self) -> None:
        for heading in ("References", "Literature"):
            with self.subTest(heading=heading):
                (found,) = _read(TEXT, *(
                    _lines((heading, *works)) for works in (
                        WORKS[:3], WORKS[3:5], WORKS[5:7], WORKS[7:])))
                self.assertEqual(
                    [entry.text for entry in found.entries], WORKS)


if __name__ == "__main__":
    unittest.main()
