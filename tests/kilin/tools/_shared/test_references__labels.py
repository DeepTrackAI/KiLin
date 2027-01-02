"""Test reference lists with labels in place of numbers.

Mathematics makes them of the authors and the year ("[Ash70]"), and computer
science prints both as they are cited ("[Ashkin et al., 1986]").

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import unittest

from kilin.tools._shared.references import ReferenceList, reference_lists
from tests.kilin.tools._shared._references_support import (
    LAYOUT,
    WORKS as TWELVE_WORKS,
    pdf_page,
)
from tests.kilin.tools._shared._support import chunk


WORKS = {
    "Abe19": "R. Abel. Kites in spring. J. Wind, 3(4):156–159, 2019.",
    "BC16": "M. Brook and S. Cole. The book of kites. Sand Press, 2016.",
    "DEF+18b": "I. Dunn, L. Ek, and N. Falk. Strings of the kites and "
               "their history. J. Wind, 2:594, 2018.",
    "vdG2009": "P. van der Gran. Rules for kites, with 12 maps",
    "HI98": "T. Holm and N. Ivar. Wind [in Danish]. Sand Press, 1998.",
}


def _read(text: str, *, paged: bool = True) -> ReferenceList:
    """Return the only list of a text.

    Parameters
    ----------
    text: str
        The text.
    paged: bool, optional
        Whether it is a page of a PDF. Defaults to True.

    Returns
    -------
    ReferenceList
        Its list.

    """

    passage = pdf_page(text) if paged else chunk("a", text)
    (found,) = reference_lists((passage,), LAYOUT)
    return found


class TestLabels(unittest.TestCase):

    def test_each_label_begins_a_reference(self) -> None:
        printed = [f"[{label}] {work}" for label, work in WORKS.items()]
        wrapped = [
            line.replace("of ", "of\n").replace(" 2018", "\n2018")
            for line in printed]
        spaced = [line.replace("DEF+18b", "DEF + 18b") for line in printed]
        for lines, paged in (
            (printed, True), (wrapped, True), (spaced, True),
            (["Labels are made of names and years.", *printed], True),
            (["", *"\n\n".join(printed).split("\n")], False),
        ):
            with self.subTest(lines=lines[:3], paged=paged):
                text = "\n".join(("Kites fly [Abe19].", "References", *lines))
                found = _read(text, paged=paged)
                self.assertEqual(
                    [(entry.number, entry.printed, entry.label)
                     for entry in found.entries],
                    [(number, False, label)
                     for number, label in enumerate(WORKS, start=1)])
                self.assertEqual(
                    [" ".join(entry.text.split()) for entry in found.entries],
                    list(WORKS.values()))

    def test_authors_and_year_in_front_of_a_reference(self) -> None:
        works = (
            ("Abel, {}", "Rolf Abel. Kites in spring. J. Wind, 3:156–159, "
             "2019."),
            ("Brook and Cole, {}", "Mia Brook and Sam Cole. The book of "
             "kites. Sand Press, 2016."),
            ("Dunn et al., {}", "Ida Dunn, Lars Ek, and Nils Falk. Strings. "
             "J. Wind, 2:594, 2018."),
            ("The Kite Office, {}", "The Kite Office. Rules for kites, 2009."),
        )
        # Two labels have digits at least.
        for years in (("2019",) * 4, ("2016a",) * 4,
                      ("2019", "n.d.", "n.d.", "2009")):
            labels = [label.format(year)
                      for (label, _), year in zip(works, years)]
            for form in ("{}, {}", "{} {}", "{}{}", "{}({})"):
                lines = [
                    f"[{form.format(*label.rsplit(', ', 1))}] {work}"
                    for label, (_, work) in zip(labels, works)]
                with self.subTest(lines=lines):
                    found = _read("\n".join(("Kites.", "References", *lines)))
                    self.assertEqual(
                        [(entry.label, entry.text) for entry in found.entries],
                        list(zip(labels, [work for _, work in works])))

    def test_number_or_label_alone_on_its_line(self) -> None:
        """TeX prints a wide space behind it, which can divide the line."""

        # The third one has no clear end, and the fourth begins with a number.
        works = [*TWELVE_WORKS[:2], "Cole, R. Rules for kites, with 12 maps.",
                 "12. Kite Day of Skagen. Sand Press (2014).",
                 *TWELVE_WORKS[4:6]]
        for marks in (("[1]", "[2]", "[3]", "[4]", "[5]", "[6]"),
                      ("1.", "2.", "3.", "4.", "5.", "6."),
                      ("[Abe11]", "[Bro12]", "[CDE+13]", "[Dun]", "[Ek15]",
                       "[Fal16]")):
            for alone in ((1, 3, 4), (0, 5), range(5)):
                lines = [f"{mark}{chr(10) if index in alone else ' '}{work}"
                         for index, (mark, work) in enumerate(
                             zip(marks, works))]
                with self.subTest(marks=marks, alone=alone):
                    found = _read("\n".join((
                        "Kites fly.", "References", *lines)))
                    self.assertEqual(
                        [(entry.number, entry.text)
                         for entry in found.entries],
                        list(enumerate(works, start=1)))

    def test_number_alone_inside_a_reference(self) -> None:
        works = [TWELVE_WORKS[0], "Brook, R. Kites, volume\n3.\nSand Press, "
                 "Skagen (2012).", *TWELVE_WORKS[2:6]]
        for gap in (" ", "\n"):
            with self.subTest(gap=gap):
                found = _read("\n".join(("Kites fly.", "References", *(
                    f"[{number}]{gap if number > 3 else ' '}{work}"
                    for number, work in enumerate(works, start=1)))))
                self.assertEqual(
                    [entry.number for entry in found.entries],
                    list(range(1, 7)))
                self.assertTrue(found.entries[1].text.startswith("Brook"))

    def test_numbers_of_a_supplement(self) -> None:
        text = "\n".join((
            "Kites fly.", "References", *(
                f"[S{number}] {work}"
                for number, work in enumerate(WORKS.values(), start=1))))
        self.assertEqual(
            [(entry.number, entry.label, entry.text)
             for entry in _read(text).entries],
            [(number, f"S{number}", work)
             for number, work in enumerate(WORKS.values(), start=1)])

    def test_labels_without_digits(self) -> None:
        names = ("A", "BC", "DEF+", "Gra", "HI")
        for count, labels in (
            (5, names), (4, ("",) * 4),
        ):
            works = list(WORKS.values())[:count]
            with self.subTest(count=count):
                text = "\n".join((
                    "Kites fly.", "References",
                    *(f"[{name}] {work}" for name, work in zip(names, works))))
                self.assertEqual(
                    tuple(entry.label for entry in _read(text).entries),
                    labels)

    def test_label_of_a_work_without_a_year(self) -> None:
        text = "\n".join((
            "Kites fly.", "References", "[Abe] R. Abel. Kites in spring. In "
            "preparation.", "[BC16] M. Brook and S. Cole. The book of kites",
            "[Danish] with maps. Sand Press, 2016.",
            "[DEF+] I. Dunn et al. Strings of kites. Unpublished.",
            "[Gra09] P. Gran. Rules for kites. Sand Press, 2009."))
        self.assertEqual(
            [(entry.label, entry.text) for entry in _read(text).entries],
            [("Abe", "R. Abel. Kites in spring. In preparation."),
             ("BC16", "M. Brook and S. Cole. The book of kites [Danish] with "
              "maps. Sand Press, 2016."),
             ("DEF+", "I. Dunn et al. Strings of kites. Unpublished."),
             ("Gra09", "P. Gran. Rules for kites. Sand Press, 2009.")])

    def test_a_label_keeps_its_reference_when_another_is_dropped(self) -> None:
        text = "\n".join((
            "Kites fly.", "References", "[Abe19] R. Abel. Kites. J. Wind, "
            "2019.", "[Bro16] Kites.", "[Col18] S. Cole. Tails. J. Wind, "
            "2018."))
        self.assertEqual(
            [(entry.number, entry.label) for entry in _read(text).entries],
            [(1, "Abe19"), (2, "Col18")])

    def test_brackets_that_are_no_labels(self) -> None:
        second = "Brook, M., & Cole, S. (2016). The book of kites."
        for first in (
            "[Abe19] R. Abel. Kites in spring. J. Wind, 3:156, 2019.",
            "[Translated] Abel, R. Kites in spring. J. Wind, 3:156, 2019.",
            "[Kites 2019] Abel, R. Kites in spring. J. Wind, 3:156, 2019.",
            "Abel, R. (2019). Kites in spring, strings and tails.\n"
            "[Sand Press 2019] and\n[J. Wind 2020] have it.",
        ):
            with self.subTest(first=first):
                found = _read("\n".join((
                    "Kites fly.", "References", first, second)))
                self.assertEqual(
                    [(entry.text, entry.label) for entry in found.entries],
                    [(" ".join(first.split()), ""), (second, "")])


if __name__ == "__main__":
    unittest.main()
