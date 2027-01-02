"""Test reading a reference list whose columns are mixed in the passages.

The index reads the two columns of a page in another order than a reader. A
second reading has them one below the other, with the same lines.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace
from itertools import chain, zip_longest
import unittest
from unittest.mock import patch

from kilin.sources._extraction import PdfPageExtraction
from kilin.tools._shared.references import (
    ReferenceEntry,
    ReferenceList,
    _worth,
    numbered_reference_entries,
    reference_lists,
)
from tests.kilin.tools._shared._pdf_support import pdf_chunk
from tests.kilin.tools._shared._references_support import (
    LAYOUT,
    NAMES,
    WORKS as ALL_WORKS,
)


WORKS = list(ALL_WORKS[:8])
NUMBERED = [f"{index}. {work}" for index, work in enumerate(WORKS, start=1)]
DATED = [
    f"{name}, R. ({2010 + index}). Kites of the north and their strings. J. "
    f"Wind, {index}, {index}0–{index}9."
    for index, name in enumerate(NAMES[:8], start=1)
]
TEXT = ["Kites fly well [1,2].", "Their strings are", "long in spring [3–8]."]


def _mixed(left: Sequence[str], right: Sequence[str]) -> list[str]:
    """Return the lines of two columns, one of each in turn.

    Parameters
    ----------
    left: Sequence[str]
        The lines of the left column.
    right: Sequence[str]
        The lines of the right column.

    Returns
    -------
    list[str]
        The lines of both.

    """

    return [line for line in chain.from_iterable(zip_longest(left, right))
            if line is not None]


def _read(
    pages: Sequence[tuple[Sequence[str], Sequence[str]]],
) -> list[ReferenceList]:
    """Return the lists of a PDF.

    Parameters
    ----------
    pages: Sequence[tuple[Sequence[str], Sequence[str]]]
        The lines of each page as the index has them, and by columns.

    Returns
    -------
    list[ReferenceList]
        Its reference lists.

    """

    passages = [
        replace(pdf_chunk(f"p{number}", "\n".join(indexed), page=number),
                pdf_extraction=PdfPageExtraction(number, "native"))
        for number, (indexed, _) in enumerate(pages, start=1)]
    with patch("kilin.tools._shared.references.pdf_text", return_value=(
            "\f".join("\n".join(columns) for _, columns in pages))):
        found = reference_lists(passages, LAYOUT, b"%PDF")
        assert numbered_reference_entries(passages, LAYOUT, b"%PDF") == (
            list(found[-1].entries) if found else [])
    return found


class TestWorth(unittest.TestCase):

    def test_references_that_are_read_well(self) -> None:
        first, second, third = (
            ReferenceEntry(number, work, True)
            for number, work in enumerate(WORKS[:3], start=1))
        for entries, worth, ends in (
            ([], 0, 0), ([first, second, third], 3, 3),
            # One that begins inside another one, and one without its date.
            ([first, third, second], 1, 3),
            ([first, replace(second, text="Brook, R. Kites of the")], 1, 1),
            # One with the lines of several others.
            ([first, replace(second, text=" ".join(WORKS * 2))], 1, 2),
            # One with the number of another one.
            ([first, replace(second, text=NUMBERED[6])], 1, 2),
            # One that goes on with a line of the other column.
            ([first, replace(second, text=f"{WORKS[1]} {TEXT[1]}")], 2, 1),
            # Without printed numbers, the order says nothing.
            ([replace(entry, printed=False)
              for entry in (first, third, second)], 3, 3),
        ):
            with self.subTest(entries=entries):
                found = ReferenceList(0, "References", tuple(entries))
                self.assertEqual(
                    _worth([found, found]), (2 * worth, 2 * ends))


class TestMixedColumns(unittest.TestCase):

    def test_list_is_read_by_columns(self) -> None:
        for lines, works in ((NUMBERED, WORKS), (DATED, DATED)):
            for heading in (["References"], ["", "REFERENCES", ""]):
                left = [*TEXT, *heading, *lines[:3]]
                right = [*lines[3:], "Acknowledgements", "We thank Mia."]
                with self.subTest(first=lines[0], heading=heading):
                    (found,) = _read([(
                        _mixed(left, right), [*left, *right])])
                    self.assertEqual(
                        [entry.text for entry in found.entries], works)
                    self.assertEqual(
                        [entry.number for entry in found.entries],
                        list(range(1, 9)))

    def test_lines_of_the_list_do_not_cite_it(self) -> None:
        # The first page has text, the second the list as well, and the last
        # one only the end of the list. Each line keeps its number, so that a
        # citation is found again.
        left = [*TEXT, "References", *NUMBERED[:3]]
        right = NUMBERED[3:7]
        mixed = _mixed(left, right)
        end = [NUMBERED[7], "Notes [1] of the office."]
        (found,) = _read([(TEXT, TEXT), (mixed, [*left, *right]), (end, end)])
        self.assertEqual(
            [entry.text for entry in found.entries[:7]], WORKS[:7])
        self.assertEqual(
            [passage.text.strip() for passage in found.behind], [end[1]])
        first, second = found.body
        self.assertEqual(first.text, "\n".join(TEXT))
        self.assertEqual(second.start_line, 1)
        lines = second.text.split("\n")
        self.assertEqual([line for line in lines if line], TEXT)
        for line in TEXT:
            self.assertEqual(lines.index(line), mixed.index(line))

    def test_line_that_stands_twice_on_a_page(self) -> None:
        left = [*TEXT, "References", *NUMBERED[:3]]
        right = [*NUMBERED[3:], "Acknowledgements", TEXT[1]]
        (found,) = _read([(_mixed(left, right), [*left, *right])])
        self.assertCountEqual(
            [line for line in found.body[0].text.split("\n") if line], TEXT)

    def test_passages_that_share_lines(self) -> None:
        left = [*TEXT, "References", *NUMBERED[:3]]
        mixed = _mixed(left, NUMBERED[3:])
        record = PdfPageExtraction(1, "native")
        passages = [
            replace(pdf_chunk("a", "\n".join(mixed[:3]), page=1),
                    pdf_extraction=record),
            replace(pdf_chunk("b", "\n".join(mixed[2:]), page=1, line=3),
                    pdf_extraction=record)]
        with patch("kilin.tools._shared.references.pdf_text",
                   return_value="\n".join([*left, *NUMBERED[3:]])):
            (found,) = reference_lists(passages, LAYOUT, b"%PDF")
        self.assertEqual([entry.text for entry in found.entries], WORKS)
        self.assertEqual(
            [(passage.start_line + number, line) for passage in found.body
             for number, line in enumerate(passage.text.split("\n")) if line],
            [(mixed.index(line) + 1, line) for line in TEXT])

    def test_the_better_reading_counts(self) -> None:
        mixed = _mixed([*TEXT, "References", *NUMBERED[:3]], NUMBERED[3:])
        whole = [*TEXT, "References", *NUMBERED]
        # Three columns are mixed by columns, too, and the index is right.
        (found,) = _read([(whole, mixed)])
        self.assertEqual([entry.text for entry in found.entries], WORKS)
        self.assertEqual(found.body[0].text, "\n".join(TEXT) + "\n")
        # Where both are as good, the index counts.
        text = [*TEXT, "References", *DATED, "Our thanks [1] go to Mia."]
        (found,) = _read([(text, [text[-1], *text[:-1]])])
        self.assertNotIn("thanks", found.body[0].text)
        # A page with other lines is no other reading of this one.
        other = [line.replace("strings", "tails") for line in whole]
        found = _read([(mixed, other)])
        self.assertNotIn("tails", "".join(
            entry.text for item in found for entry in item.entries))

    def test_text_above_the_second_half_of_a_list(self) -> None:
        # The columns end at the same height, so the last lines of the text
        # stand above the references 5–8.
        above = ["All kites are counted in the office [5].", *(
            f"The wind of day {day} was weak, and the sand of the northern "
            "beach was dry." for day in range(1, 8))]
        for heading in (["References"], []):
            left = [*TEXT, *heading, *NUMBERED[:5]]
            right = [*above, *NUMBERED[5:]]
            with self.subTest(heading=heading):
                (found,) = _read([(_mixed(left, right), [*left, *right])])
                self.assertEqual(
                    [entry.text for entry in found.entries], WORKS)
                self.assertCountEqual(
                    [line for passage in found.body
                     for line in passage.text.split("\n") if line],
                    [*TEXT, *above])

    def test_lines_of_an_uncertain_list_cite_nothing(self) -> None:
        # Three references are too few for a list of their own.
        left = [*NUMBERED[:3], *TEXT, "References", *NUMBERED[:3]]
        (found,) = _read([(
            _mixed(left, NUMBERED[3:]), [*left, *NUMBERED[3:]])])
        self.assertEqual([entry.text for entry in found.entries], WORKS)
        self.assertEqual(found.body, ())

    def test_two_lists(self) -> None:
        left = [*TEXT, "References", *NUMBERED[:3]]
        more = ["Tails are made of silk [1,2].", "Supplementary References",
                "1. Ivar, N. Silk. J. Wind 9, 90–99 (2019).",
                "2. Jung, I. Paper. J. Wind 8, 80–89 (2018)."]
        first, second = _read([
            (_mixed(left, NUMBERED[3:]), [*left, *NUMBERED[3:]]),
            (more, more)])
        self.assertEqual([entry.text for entry in first.entries], WORKS)
        self.assertEqual(len(second.entries), 2)
        self.assertEqual(
            [[line for passage in found.body
              for line in passage.text.split("\n") if line]
             for found in (first, second)], [TEXT, more[:1]])


if __name__ == "__main__":
    unittest.main()
