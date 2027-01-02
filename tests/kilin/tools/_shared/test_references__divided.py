"""Test reading a reference list that other text divides.

Journals print the methods between the references of the main text and those
of the methods, and the numbers go on. In two columns, the last lines of a
paper can stand above the second half of its list.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Sequence
import unittest

from kilin.tools._shared.references import (
    ReferenceEntry,
    ReferenceList,
    _entry_stop,
    _list_spans,
    _together,
    joined_text,
    numbered_reference_entries,
    reference_lists,
)
from tests.kilin.tools._shared._references_support import (
    LAYOUT,
    WORKS,
    pdf_page,
)


TEXT = "Kites fly well [1,2], and their strings are long [3–8].\n\n"
METHODS = ("Methods\nWe flew each kite for an hour [9].\nIts string was made "
           "of silk [10,11].\nWe counted the knots [12].\n"
           + "The wind was weak on each day of the year, and the sand dry.\n"
           * 6)


def _numbered(works: Sequence[str], form: str = "{}. ", first: int = 1) -> str:
    """Return works as the lines of a numbered list.

    Parameters
    ----------
    works: Sequence[str]
        The works.
    form: str, optional
        How the numbers are printed. Defaults to "1. ".
    first: int, optional
        The number of the first one. Defaults to 1.

    Returns
    -------
    str
        One line for each.

    """

    return "".join(f"{form.format(number)}{work}\n"
                   for number, work in enumerate(works, start=first))


class TestDividedList(unittest.TestCase):

    def _assert_one_list(
        self, text: str, heading: str, count: int = 12, citing: str = "",
    ) -> None:
        """Check that a text has one list with the works, and what cites it.

        Parameters
        ----------
        text: str
            The text of a paper.
        heading: str
            The heading of the list.
        count: int, optional
            How many works it has. Defaults to all of them.
        citing: str, optional
            The lines that cite it. Defaults to the text and the methods.

        """

        (found,) = reference_lists([pdf_page(text)], LAYOUT)
        self.assertEqual(found.entries, tuple(
            ReferenceEntry(number, work, True)
            for number, work in enumerate(WORKS[:count], start=1)))
        self.assertEqual(
            found.label, f"{heading} ({count} entries, 1–{count})")
        self.assertEqual(joined_text(found.body).split(),
                         (citing or TEXT + METHODS).split())

    def test_numbers_go_on_behind_other_text(self) -> None:
        for form in ("{}. ", "[{}] ", "{}) "):
            for heading in ("References\n", ""):
                for second in ("", "References\n", "Methods references\n"):
                    text = (TEXT + heading + _numbered(WORKS[:8], form)
                            + METHODS + second
                            + _numbered(WORKS[8:], form, 9))
                    with self.subTest(text=text[55:75], second=second):
                        self._assert_one_list(
                            text, heading.strip()
                            or "References (no heading)")

    def test_numbers_of_other_journals(self) -> None:
        for form in ("({}) ", "{} ", "{}"):
            with self.subTest(form=form):
                self._assert_one_list(
                    TEXT + _numbered(WORKS[:8], form) + METHODS
                    + _numbered(WORKS[8:], form, 9),
                    "References (no heading)")

    def test_acknowledgements_above_the_second_column(self) -> None:
        # One line is enough if it is a heading that ends a list.
        thanks = "Acknowledgements\n"
        for heading in ("References\n", ""):
            with self.subTest(heading=heading):
                self._assert_one_list(
                    TEXT + heading + _numbered(WORKS[:6]) + thanks
                    + _numbered(WORKS[6:], first=7),
                    heading.strip() or "References (no heading)",
                    citing=TEXT + thanks)

    def test_last_lines_of_a_reference_stay_with_it(self) -> None:
        # Its year and its pages can stand below its address.
        for work in (
            "Holm, R. Kites of the north. https://doi.org/10.1/wind\n(2018).",
            "Holm, R. Kites, J. Wind 8 (2018)\n80–89.",
            "Holm, R. Kites, J. Wind 8 (2018)\nS80–S89.",
            "Holm, R. Kites. https://doi.org/10.1/wind\n8, 80–89 (2018).",
        ):
            with self.subTest(work=work):
                text = (TEXT + _numbered([*WORKS[:7], work]) + METHODS
                        + _numbered(WORKS[8:], first=9))
                (found,) = reference_lists([pdf_page(text)], LAYOUT)
                self.assertEqual(
                    found.entries[7].text, " ".join(work.split()))
                self.assertEqual(len(found.entries), 12)
        # A number of the text below is none of them.
        for line in ("12", "12 30 45", "We flew 3 kites.", "3 kites flew."):
            text = f"8. {WORKS[7]}\n{line}\n"
            with self.subTest(line=line):
                stop = _entry_stop(text, 0, len(text))
                self.assertEqual(text[:stop], f"8. {WORKS[7]}\n")

    def test_list_that_goes_on_with_a_note(self) -> None:
        note = "See https://doi.org/10.1/wind for all kites."
        for heading in ("References\n", ""):
            with self.subTest(heading=heading):
                (found,) = reference_lists([pdf_page(
                    TEXT + heading + _numbered(WORKS[:8]) + METHODS
                    + _numbered([note, *WORKS[9:]], first=9))], LAYOUT)
                self.assertEqual([entry.text for entry in found.entries],
                                 [*WORKS[:8], note, *WORKS[9:]])

    def test_numbers_that_go_on_without_a_reference(self) -> None:
        # The steps of a method can have the next numbers.
        steps = METHODS + "".join(
            f"{number}. Hold the kite for {number} minutes.\n"
            for number in range(9, 16))
        for heading in ("References\n", ""):
            with self.subTest(heading=heading):
                (found,) = reference_lists([pdf_page(
                    TEXT + heading + _numbered(WORKS[:8]) + steps)], LAYOUT)
                self.assertEqual(
                    [entry.text for entry in found.entries],
                    list(WORKS[:8]))

    def test_parts_that_are_not_clear(self) -> None:
        for text in (
            # The first part is as short as a few notes.
            _numbered(WORKS[:4]) + METHODS + _numbered(WORKS[4:], first=5),
            # The numbers of the second part stand in front of its works.
            _numbered(WORKS[:7]) + METHODS + "8.\n9.\n10.\n11.\n12.\n"
            + "\n".join(WORKS[7:]),
        ):
            with self.subTest(text=text[-30:]):
                self.assertEqual(
                    reference_lists([pdf_page(TEXT + text)], LAYOUT), [])

    def test_name_of_a_part(self) -> None:
        text = (f"{TEXT}References\n" + _numbered(WORKS[:8]) + METHODS
                + _numbered(WORKS[8:], first=9))
        self.assertEqual(
            [(span.heading, span.number) for span in _list_spans(text)],
            [("References", 1), ("References (no heading)", 9)])

    def test_lists_that_begin_again(self) -> None:
        first, second = reference_lists([pdf_page(
            TEXT + _numbered(WORKS[:6]) + METHODS
            + _numbered(WORKS[6:8], first=7)
            + "The supplement cites [1].\n" + _numbered(WORKS[:5]),
        )], LAYOUT)
        self.assertEqual(
            [first.label, second.label],
            ["References (no heading, list 1) (8 entries, 1–8)",
             "References (no heading, list 2) (5 entries, 1–5)"])
        self.assertEqual(joined_text(second.body).strip(),
                         "The supplement cites [1].")

    def test_lists_together(self) -> None:
        def listed(first: int, last: int, printed: bool = True, **rest):
            """Return a list with these numbers.

            Parameters
            ----------
            first: int
                The number of its first entry.
            last: int
                The number of its last entry.
            printed: bool, optional
                Whether the paper prints them. Defaults to True.
            **rest
                Other attributes of the list.

            Returns
            -------
            ReferenceList
                The list.

            """

            return ReferenceList(first, f"From {first}", tuple(
                ReferenceEntry(number, f"Work {number}", printed)
                for number in range(first, last + 1)), **rest)

        for lists, numbers in (
            ([], []),
            ([listed(1, 5)], [(1, 5)]),
            ([listed(1, 5), listed(6, 9), listed(10, 11)], [(1, 11)]),
            # One number is missing between them, or too many are.
            ([listed(1, 5), listed(8, 9)], [(1, 9)]),
            ([listed(1, 5), listed(9, 9)], [(1, 5), (9, 9)]),
            ([listed(1, 5), listed(5, 9)], [(1, 5), (5, 9)]),
            ([listed(1, 5), listed(1, 9)], [(1, 5), (1, 9)]),
            ([listed(1, 5), listed(6, 9, printed=False)], [(1, 5), (6, 9)]),
        ):
            with self.subTest(numbers=numbers):
                self.assertEqual(
                    [(found.entries[0].number, found.entries[-1].number)
                     for found in _together(lists)], numbers)
        text, methods = pdf_page(TEXT), pdf_page(METHODS)
        (whole,) = _together([
            listed(1, 2, body=(text,), left_out=("A note",)),
            listed(3, 4, body=(methods,), left_out=("A comment",),
                   behind=(text,))])
        self.assertEqual(whole, listed(
            1, 4, body=(text, methods), left_out=("A note", "A comment"),
            behind=(text,)))


class TestTextBehindTheList(unittest.TestCase):

    def test_text_behind_the_last_list(self) -> None:
        supplement = ("Supplementary References\n" + _numbered(WORKS[:5])
                      + "Supplementary Methods\nThe knots are old [5].\n")
        main = f"{TEXT}References\n" + _numbered(WORKS[:8]) + METHODS
        for text, behind in (
            (main, [METHODS]),
            # What stands in front of a list cites this one.
            (main + supplement,
             ["", "Supplementary Methods\nThe knots are old [5].\n"]),
            # The second half of a list, and the text behind it.
            (main + _numbered(WORKS[8:], first=9) + "Notes\nAs in [3].\n",
             ["Notes\nAs in [3].\n"]),
            (f"{TEXT}References\n" + _numbered(WORKS[:8]), [""]),
            # Three references are too few for a list of their own.
            (main + _numbered(WORKS[:3]), [""]),
        ):
            with self.subTest(text=text[-40:]):
                self.assertEqual(
                    [joined_text(found.behind).split() for found in
                     reference_lists([pdf_page(text)], LAYOUT)],
                    [part.split() for part in behind])

    def test_lines_behind_the_list_keep_their_numbers(self) -> None:
        text = f"{TEXT}References\n" + _numbered(WORKS[:8]) + METHODS
        (found,) = reference_lists([pdf_page(text)], LAYOUT)
        (passage,) = found.behind
        first = passage.text.splitlines()
        self.assertEqual(
            text.splitlines()[passage.start_line - 1:][:len(first)], first)


class TestLinesBetweenReferences(unittest.TestCase):

    def test_short_text_divides_nothing(self) -> None:
        head = "The Wind | May 2020 | 7\nKites of the north\nReview\n"
        for between in (head, "This work compares\nall kites of the\nbeach, "
                        "and\neach string\non it.\n", f"{'sand ' * 80}\n"):
            for place in (3, 11):
                text = (TEXT + _numbered(WORKS[:place]) + between
                        + _numbered(WORKS[place:], first=place + 1))
                with self.subTest(between=between, place=place):
                    (found,) = reference_lists([pdf_page(text)], LAYOUT)
                    self.assertEqual(len(found.entries), 12)
                    self.assertEqual(joined_text(found.body).strip(),
                                     TEXT.strip())
                    for entry, work in zip(found.entries, WORKS):
                        self.assertTrue(entry.text.startswith(work))

    def test_length_of_the_text_between_references(self) -> None:
        # One word more, and the list goes on behind another text.
        for count, citing in ((80, ""), (81, f"{'sand ' * 81}")):
            text = (TEXT + _numbered(WORKS[:6]) + "sand " * count + "\n"
                    + _numbered(WORKS[6:], first=7))
            with self.subTest(count=count):
                (found,) = reference_lists([pdf_page(text)], LAYOUT)
                self.assertEqual(len(found.entries), 12)
                self.assertEqual(joined_text(found.body).split(),
                                 (TEXT + citing).split())

    def test_many_lines_between_references(self) -> None:
        # Two of twelve are too many, unless the lines say nothing: then it
        # is a text with numbers.
        for line, count in (
            ("The wind is strong in spring.\n", 0), ("9\n", 1), ("••\n", 1),
            ("The Wind | https://wind.example.org 9 / 12\n", 1),
        ):
            text = (TEXT + _numbered(WORKS[:3]) + line
                    + _numbered(WORKS[3:6], first=4) + line
                    + _numbered(WORKS[6:], first=7))
            with self.subTest(line=line):
                self.assertEqual(
                    len(reference_lists([pdf_page(text)], LAYOUT)), count)

    def test_notes_between_references(self) -> None:
        note = "The office counts all kites, see https://doi.org/10.1/wind"
        for works, count in (
            ([*WORKS[:3], note, note, *WORKS[5:]], 1),
            # Notes first or last, or more notes than references.
            ([note, *WORKS[1:]], 0), ([*WORKS[:11], note], 0),
            ([WORKS[0], *[note] * 10, WORKS[11]], 0),
            # The end of the last one is not clear.
            ([*WORKS[:11], "Lind, R. (2022). Kites in the wind\nWe thank "
              "Mia."], 0),
        ):
            with self.subTest(works=works):
                self.assertEqual(len(reference_lists(
                    [pdf_page(TEXT + _numbered(works))], LAYOUT)), count)

    def test_mixed_columns_are_not_divided(self) -> None:
        # The numbers 1–5 and 9–12 stand in the left column, 6–8 in the right
        # one. What stands between 5 and 6 is no other text.
        for head in ("", "The Wind | May 2020 | 7\n"):
            mixed = (_numbered(WORKS[:5]) + head
                     + _numbered(WORKS[8:], first=9)
                     + _numbered(WORKS[5:8], first=6))
            with self.subTest(head=head):
                self.assertEqual(
                    reference_lists([pdf_page(TEXT + mixed)], LAYOUT), [])
                # Below a heading, nothing of it is lost.
                text = " ".join(
                    entry.text for entry in numbered_reference_entries(
                        [pdf_page(f"{TEXT}References\n{mixed}")], LAYOUT))
                for work in WORKS:
                    self.assertIn(work, text)

    def test_numbers_in_front_of_the_references(self) -> None:
        # Some numbers stand alone, and their references follow. So the end of
        # the list is not sure, or what stands between two numbers is no other
        # text.
        for first, last in ((2, 6), (10, 12)):
            text = (f"{TEXT}References\n" + _numbered(WORKS[:first])
                    + "".join(f"{number}.\n" for number in
                              range(first + 1, last + 1))
                    + "\n".join(WORKS[first:last]) + "\n"
                    + _numbered(WORKS[last:], first=last + 1))
            with self.subTest(first=first):
                entries = numbered_reference_entries([pdf_page(text)], LAYOUT)
                self.assertEqual(
                    [entry.text for entry in entries], list(WORKS))

    def test_marks_in_front_of_numbers(self) -> None:
        text = TEXT + "".join(
            f"{'•• ' if number % 3 == 0 else ''}{line}\n" for number, line in
            enumerate(_numbered(WORKS).splitlines(), start=1))
        (found,) = reference_lists([pdf_page(text)], LAYOUT)
        self.assertEqual([entry.text for entry in found.entries], list(WORKS))


if __name__ == "__main__":
    unittest.main()
