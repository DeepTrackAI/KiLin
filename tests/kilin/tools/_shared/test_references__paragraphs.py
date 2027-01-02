"""Test reference lists in files without pages, such as Word files.

An empty line ends a paragraph there. Most paragraphs are one reference, but
some go on with the one before, and some are no reference.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest
from unittest.mock import patch

from kilin.tools._shared import references
from kilin.tools._shared.references import (
    ReferenceList,
    reference_entries,
    reference_lists,
)
from tests.kilin.tools._shared._references_support import (
    LAYOUT,
    WORKS,
    pdf_page,
)
from tests.kilin.tools._shared._support import chunk


ABEL = "Abel, R. (2019). Kites in spring. Journal of Wind, 3, 45–67."
BROOK = "Brook, M., & Cole, S. (2016). The book of kites. Sand Press."
YOUNG = "Young, Z. (2018). Why tails flutter. Wind Letters, 7, 12–19."


def _list(*paragraphs: str, heading: str = "# References") -> ReferenceList:
    """Return the list of a file with these paragraphs.

    Parameters
    ----------
    *paragraphs: str
        The paragraphs below the heading.
    heading: str, optional
        The heading. Defaults to ``"# References"``.

    Returns
    -------
    ReferenceList
        Its reference list.

    """

    text = "\n\n".join(("Kites fly.", heading, *paragraphs, ""))
    (found,) = reference_lists((chunk("a", text),), LAYOUT)
    return found


def _texts(found: ReferenceList) -> list[str]:
    """Return the references of a list.

    Parameters
    ----------
    found: ReferenceList
        The list.

    Returns
    -------
    list[str]
        The text of each.

    """

    return [entry.text for entry in found.entries]


class TestParagraphs(unittest.TestCase):

    def test_each_paragraph_is_a_reference(self) -> None:
        for paragraphs in (
            (ABEL, BROOK, YOUNG),
            # Without authors, without a full stop, without a date.
            (ABEL, "Map of the beach. (2017). https://kites.example/map",
             "Rules for kites, 3rd edition, City of Skagen, 2012.", YOUNG),
            ("Abel R (2019) Kites in spring. Sand Press, Skagen",
             "Brook M, Cole S (2016) The book of kites. Sand Press, Skagen",
             "Young Z (2018) Why tails flutter. Sand Press, Skagen"),
            (ABEL, "Brook, M. Notes on the beach. Never printed.",
             "Cole, S. Kites. Journal of Wind, 5, 1–2.", YOUNG),
            # A first word that is small, a number or a mark.
            ("Abel R (2019) Kites in spring. Sand Press, Skagen",
             "van Dijk T (2018) Wind for kites. Sand Press, Skagen.",
             "3rd Kite Congress: all talks of the first two days, 2014.",
             "#kites on the beach. (2017). https://kites.example/beach",
             YOUNG),
            # An address says enough about a page.
            (ABEL, "Kites of our days. https://kites.example/today", YOUNG),
        ):
            with self.subTest(paragraphs=paragraphs[1]):
                found = _list(*paragraphs)
                self.assertEqual(_texts(found), list(paragraphs))
                self.assertEqual(found.left_out, ())
                text = "\n\n".join(("# References", *paragraphs))
                self.assertEqual(
                    reference_entries((chunk("a", text),), LAYOUT),
                    list(paragraphs))

    def test_paragraphs_that_go_on(self) -> None:
        for paragraphs, last in (
            # The address of a work below it, in one piece or in two.
            ((ABEL, "https://doi.org/10.1000/wind.3", "PMID: 7654321", BROOK,
              "DOI: 10.1000/sand.1", YOUNG), YOUNG),
            (("Abel, R. (2019). Kites. https://kites.example/10.1000/a-",
              "Map_of_2018.html", BROOK, YOUNG), YOUNG),
            # Text from a PDF has a paragraph for each line.
            (("Abel, R., Brook, M., Cole, S., Dunn, I.,",
              "Ek, L., 2019. Kites in spring and", "summer. J. Wind 3,",
              "45–67. https://doi.org/10.1000/wind.", "3.1.",
              "Brook, M., 2016. The book of kites", "of 2015. Sand Press.",
              YOUNG), YOUNG),
            (("1. Abel R. Kites in spring and", "summer. J Wind. 2019;3:45.",
              "2. Brook M. The book of", "kites. Sand Press; 2016.",
              f"3. {YOUNG}"), YOUNG),
            (("Abel, R. Kites in spring.", "Journal of Wind, 3, 45, 2019.",
              "Brook, M. The book of 2015, with", "4 maps of 2014 and",
              "two of 2013. Sand Press, 2016.", YOUNG), YOUNG),
            (("Abel, R. Kites in the years of", "Cole, S. Sand Press, 2019.",
              "Brook, M. (2016). The book of kites (in colour)",
              "and all its maps. Sand Press.", YOUNG), YOUNG),
            # Authors and year stand in a line of their own.
            (("Abel, R. 2019.", "Vitamin D, sand and kites. J. Wind 3, 4.",
              BROOK, YOUNG), YOUNG),
        ):
            with self.subTest(paragraph=paragraphs[1]):
                found = _list(*paragraphs)
                self.assertEqual(
                    [text[:4] for text in _texts(found)],
                    ["Abel", "Broo", "Youn"])
                self.assertEqual(_texts(found)[-1], last)
                self.assertEqual(found.left_out, ())
                self.assertEqual(
                    " ".join(_texts(found)).count("10.1000/"),
                    " ".join(paragraphs).count("10.1000/"))

    def test_lines_in_one_paragraph(self) -> None:
        found = _list(f"{ABEL}\n{BROOK}\n{YOUNG}")
        self.assertEqual(_texts(found), [ABEL, BROOK, YOUNG])
        wrapped = [
            text.replace(". ", ".\n", 2).replace("Wind", "Wind\n")
            for text in (ABEL, BROOK, YOUNG)
        ]
        self.assertEqual(
            [" ".join(text.split()) for text in _texts(_list(*wrapped))],
            [" ".join(text.split()) for text in wrapped])

    def test_text_that_is_no_reference_is_left_out(self) -> None:
        note = "Useful for the part on tails, but the kites are small."
        thanks = "The bakery paid for the string."
        for numbered in (False, True):
            with self.subTest(numbered=numbered):
                works = [
                    f"{n}. {work}" if numbered else work for n, work
                    in enumerate((ABEL, BROOK, YOUNG), start=1)
                ]
                found = _list(works[0], note, works[1], works[2], thanks)
                self.assertEqual(_texts(found), [ABEL, BROOK, YOUNG])
                self.assertEqual(found.left_out, (note, thanks))

    def test_short_references(self) -> None:
        works = (
            "https://kites.example/beach", "https://kites.example/today",
            ABEL, "https://kites.example/abel", "Brook, 2016.", YOUNG,
        )
        names = [
            works[0], works[1], f"{ABEL} {works[3]}", "Brook, 2016.", YOUNG]
        text = "\n\n".join(("Kites fly.", "# References", *works, ""))
        for numbered in (False, True):
            with self.subTest(numbered=numbered):
                if numbered:
                    text = "\n".join((
                        "Kites fly.", "References",
                        *(f"{n}. {name}" for n, name in enumerate(names, 1))))
                passage = pdf_page(text) if numbered else chunk("a", text)
                (found,) = reference_lists(
                    (passage,), LAYOUT, accept_short=lambda entry: False)
                self.assertEqual(
                    (_texts(found), found.left_out), (names, ()))
        # Nobody says that short ones are enough: they are named.
        found = _list(*works[2:])
        self.assertEqual(_texts(found), [names[2], YOUNG])
        self.assertEqual(found.left_out, ("Brook, 2016.",))
        # On a page, a short line without a number is a part of its print.
        books = [
            "Abel, R. Kites in spring. Sand Press, 2019.",
            "Young, Z. Why tails flutter. Sand Press, 2018.",
        ]
        text = "\n".join((
            "Kites fly.", "References", books[0], "Drawn in 2016.", books[1]))
        (found,) = reference_lists(
            (pdf_page(text),), LAYOUT, accept_short=lambda entry: True)
        self.assertEqual((_texts(found), found.left_out), (books, ()))

    def test_a_missing_number(self) -> None:
        works = [f"{chr(65 + n)}bel, R. (201{n}). Kites. J. Wind, {n}, 4–5."
                 for n in range(7)]
        found = _list(*(
            work if n == 2 else f"{n}. {work}"
            for n, work in enumerate(works, start=1)
        ))
        self.assertEqual(
            [(entry.number, entry.printed) for entry in found.entries],
            [(1, True), (2, False), *((n, True) for n in range(3, 8))])

    def test_headings_in_and_behind_the_list(self) -> None:
        found = _list("## Articles", f"{ABEL}\n## Books", "### Old ones",
                      BROOK, "## Y", YOUNG)
        self.assertEqual(_texts(found), [ABEL, BROOK, YOUNG])
        map_ = "Map of the beach, printed in Skagen by the city, 2017."
        found = _list(f"1. {ABEL}", "## Maps", f"2. {map_}", "## Books",
                      f"3. {BROOK}")
        self.assertEqual(_texts(found), [ABEL, map_, BROOK])
        found = _list(ABEL, BROOK, "## Notes on the kites",
                      "We built three kites, as Abel (2019) has shown.",
                      "They flew for nine days.")
        self.assertEqual(_texts(found), [ABEL, BROOK])
        self.assertEqual(found.left_out, ())

    def test_works_of_earlier_centuries(self) -> None:
        guild = "Guild of Kites (1612). Rules of the guild. London."
        hooke = "Hooke, R. (1678). Lectures of spring. John Martyn."
        found = _list("## Printed sources", guild, hooke, "## Literature",
                      ABEL, "## Thanks", "We thank the archive.")
        self.assertEqual(_texts(found), [guild, hooke, ABEL])
        self.assertEqual(found.left_out, ())

    def test_numbers_in_a_paragraph_of_their_own(self) -> None:
        """A note between the references is still no part of one."""

        for gap in ("\n", "\n\n"):
            paragraphs = [f"{number}.{gap}{work}"
                          for number, work in enumerate(WORKS[:6], start=1)]
            paragraphs.insert(3, "The bakery paid for the string.")
            with self.subTest(gap=gap):
                found = _list(*paragraphs)
                self.assertEqual(_texts(found), list(WORKS[:6]))
                self.assertEqual(
                    found.left_out, ("The bakery paid for the string.",))

    def test_empty_lines_on_a_page_say_nothing(self) -> None:
        """A manuscript with double spacing has one behind each line."""

        text = "\n\n".join((
            "Kites fly.", "References",
            "Abel, R. (2019). Kites in spring and how they", "fly. Talk",
            "# 7 of the Kite Congress. Sand Press.",
            "Brook, M., & Cole, S. (2016). The book of kites and",
            "All Their Tails in the Wind. Sand Press.", YOUNG, "",
        ))
        works = [
            "Abel, R. (2019). Kites in spring and how they fly. Talk # 7 of "
            "the Kite Congress. Sand Press.",
            "Brook, M., & Cole, S. (2016). The book of kites and All Their "
            "Tails in the Wind. Sand Press.",
            YOUNG,
        ]
        (found,) = reference_lists((pdf_page(text),), LAYOUT)
        self.assertEqual((_texts(found), found.left_out), (works, ()))
        # The same file, as it is read before it is in the index.
        with patch.object(references, "pdf_text", return_value=text):
            (found,) = reference_lists((), LAYOUT, Path("kites.pdf"))
            self.assertEqual((_texts(found), found.left_out), (works, ()))
            self.assertEqual(
                reference_entries((), LAYOUT, Path("kites.pdf")), works)


if __name__ == "__main__":
    unittest.main()
