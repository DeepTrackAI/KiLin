"""Test what the pages of a reference list have besides its references.

Their heads and feet repeat on each page, and can look like a reference. Behind
the last one, the page can go on with other text.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import replace
import re
import time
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


class TestEndOfTheList(unittest.TestCase):
    """Text without a known heading behind the last reference."""

    LIVES = [f"Ruth Abel has flown kites on beach {number} of Skagen since"
             for number in range(12)]
    NUMBERED = [f"{number}. {name}, R. Kites of the north and\ntheir strings. "
                f"J. Wind {number}, {number}0–{number}9 (2019)."
                for number, name in enumerate(NAMES[:6], start=1)]

    def _texts(self, works: Sequence[str]) -> list[str]:
        """Return references without their numbers, each on one line.

        Parameters
        ----------
        works: Sequence[str]
            The references as printed.

        Returns
        -------
        list[str]
            Their texts.

        """

        return [re.sub(r"^\d+\. ", "", " ".join(work.split()))
                for work in works]

    def test_lives_of_the_authors(self) -> None:
        for works, doi in (
            (self.NUMBERED, ""),
            (self.NUMBERED, "https://doi.org/10.1000/kites.6"),
            ([*self.NUMBERED[:5], "6. Falk, R. (2019). The book of kites and\n"
              "their strings. Sand Press."], ""),
            ([*WORKS[:7], "Holm, R. (2018). Kites of the north and their\n"
              "strings. J. Wind, 8, 80–89."], ""),
            ([*WORKS[:7], "Holm, R. (2018). The book of\nkites. Sand Press."],
             ""),
            ([*WORKS[:7], "Holm, R. (2018). The book of\nkites. Sand Press."],
             "https://doi.org/10.1000/kites.8"),
            ([*WORKS[:7], "Holm, R. (2018). Kites of the north. J. Wind, 8, "
              "80–89.\nPMID: 21280088"], ""),
            # Its first line ends with a full stop by chance.
            ([*WORKS[:7], "Holm, R. (2018). The kites of the north, and of "
              "the south.\nSand Press."], ""),
            # Its title ends with a short line, and the journal follows.
            ([*WORKS[:7], "Holm, R. (2018). Kites of the north, and how\n"
              "they fly.\nJ. Wind 8, 80–89."], ""),
        ):
            entries = self._texts(works)
            entries[-1] = f"{entries[-1]} {doi}".strip()
            page = _lines(filter(None, (
                TEXT, "References", *works, doi, *self.LIVES)))
            with self.subTest(works=works[-1], doi=doi):
                (found,) = _read(page)
                self.assertEqual(
                    [entry.text for entry in found.entries], entries)

    def test_text_in_which_some_lines_end_with_a_number(self) -> None:
        text = [f"{line} May {number}." if number % 12 == 0 else line
                for number, line in enumerate(self.LIVES * 7, start=10)]
        self.assertGreater(sum(line.endswith(".") for line in text), 5)
        work = "Falk, R. (2019). Kites of the north."
        (found,) = _read(_lines((TEXT, "References", *self.NUMBERED[:5],
                                 f"6. {work}", *text)))
        self.assertEqual(found.entries[-1].text, work)

    def test_references_whose_numbers_are_missing(self) -> None:
        """The last number stands in front of all of them."""

        works = [f"{number}. {work}"
                 for number, work in enumerate(WORKS[:5], start=1)]
        (found,) = _read(_lines((TEXT, "References", *works, *WORKS)))
        self.assertEqual(len(found.entries), 5)
        self.assertTrue(found.entries[-1].text.endswith(WORKS[-1]))

    def test_date_some_lines_behind_a_short_title(self) -> None:
        works = [f"{number}. {name}, R. Kites of the north. Sand Press."
                 for number, name in enumerate(NAMES[:5], start=1)]
        last = ("Falk, R. Kites of silk.\nIn a book about the kites of the "
                "north and the south,\nwith maps of all beaches on which they "
                "fly, and with\nmany tables. Skagen 2018, Sand Press.")
        (found,) = _read(_lines((
            TEXT, "References", *works, f"6. {last}", *self.LIVES)))
        self.assertEqual(found.entries[-1].text, " ".join(last.split()))

    def test_text_that_has_no_end(self) -> None:
        (found,) = _read(_lines((
            TEXT, "References", *self.NUMBERED, "7. Gran, R. Silk, and how it",
            *self.LIVES)))
        self.assertEqual(len(found.entries), 7)
        self.assertTrue(found.entries[-1].text.endswith(self.LIVES[-1]))

    def test_thousands_of_names_are_read_in_no_time(self) -> None:
        names = [f"R. Abel{number}, M. Brook{number + 1}, S. Cole{number},"
                 for number in range(6000)]
        start = time.perf_counter()
        (found,) = _read(_lines((
            TEXT, "References", *self.NUMBERED, "7. Gran, R. Silk, by", *names
        )))
        self.assertLess(time.perf_counter() - start, 5)
        self.assertEqual([entry.text for entry in found.entries][:6],
                         self._texts(self.NUMBERED))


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
