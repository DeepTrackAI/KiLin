"""Test reference lists that print a dash for the authors of the entry before.

Chicago, the MLA and many journals of the humanities and of economics print
"———, 2016." or "---. Kites." for a second work of the same authors.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from collections.abc import Sequence
import unittest

from kilin.tools._shared.author_year import entry_keys, with_authors
from kilin.tools._shared.references import reference_lists
from tests.kilin.tools._shared._references_support import LAYOUT, pdf_page
from tests.kilin.tools._shared._support import chunk


DASHES = ("———", "—", "---", "- - -", "___", "– – –", "⸻", "__________")


def _lines(*lines: str) -> list[str]:
    """Return the references of a page with these lines.

    Parameters
    ----------
    *lines: str
        The lines below the heading.

    Returns
    -------
    list[str]
        The text of each reference.

    """

    text = "\n".join(("Kites fly.", "References", *lines))
    (found,) = reference_lists((pdf_page(text),), LAYOUT)
    return [entry.text for entry in found.entries]


def _paragraphs(paragraphs: Sequence[str]) -> list[str]:
    """Return the references of a Word file with these paragraphs.

    Parameters
    ----------
    paragraphs: Sequence[str]
        The paragraphs below the heading.

    Returns
    -------
    list[str]
        The text of each reference.

    """

    text = "\n\n".join(("Kites fly.", "# References", *paragraphs))
    (found,) = reference_lists((chunk("a", text),), LAYOUT)
    return [entry.text for entry in found.entries]


class TestSameAuthors(unittest.TestCase):

    def test_lines_of_a_page(self) -> None:
        for dash in DASHES:
            with self.subTest(dash=dash):
                texts = _lines(
                    "Abel, R., Brook, M., 2015. Kites. Wind Lett. 13, 1–9.",
                    f"{dash}, 2016. Strings and what",
                    "breaks them. Wind Lett. 14, 2–5.",
                    f"{dash}, 2017. Tails. Wind Lett. 15, 2–5.",
                    "Cole, S., 2016. Sand — a history",
                    "— or two. Sand Press.",
                )
                self.assertEqual(texts, [
                    "Abel, R., Brook, M., 2015. Kites. Wind Lett. 13, 1–9.",
                    "Abel, R., Brook, M., 2016. Strings and what breaks them. "
                    "Wind Lett. 14, 2–5.",
                    "Abel, R., Brook, M., 2017. Tails. Wind Lett. 15, 2–5.",
                    "Cole, S., 2016. Sand — a history — or two. Sand Press.",
                ])
                self.assertEqual(
                    [(key.first, key.second, key.year)
                     for key in entry_keys(list(enumerate(texts)))],
                    [("abel", "brook", "2015"), ("abel", "brook", "2016"),
                     ("abel", "brook", "2017"), ("cole", "", "2016")])

    def test_paragraphs_of_a_word_file(self) -> None:
        for dash in DASHES:
            with self.subTest(dash=dash):
                self.assertEqual(
                    _paragraphs((
                        "Abel, Rita. Kites. Skagen: Sand Press, 2015.",
                        f"{dash}. Strings. Skagen: Sand Press, 2016",
                        f"{dash} (2017). Tails. Skagen: Sand Press.",
                        "Danish Kite Society. 2014. Rules. Sand Press.",
                        f"{dash}. 2018. More rules. Sand Press.",
                    )), [
                        "Abel, Rita. Kites. Skagen: Sand Press, 2015.",
                        "Abel, Rita. Strings. Skagen: Sand Press, 2016",
                        "Abel, Rita (2017). Tails. Skagen: Sand Press.",
                        "Danish Kite Society. 2014. Rules. Sand Press.",
                        "Danish Kite Society. 2018. More rules. Sand Press.",
                    ])

    def test_lines_that_begin_no_reference(self) -> None:
        # A place is no author: it stands above the last one in the alphabet.
        others = [f"{name}. Strings. Skagen, Denmark: Sand Press, 2012."
                  for name in ("Ek, Lars", "Falk, Nina", "Holm, Tove")]
        self.assertEqual(_lines(
            "Dunn, Ida. Kites. Skagen, Denmark: Sand Press, 2015.",
            "———. Tails in 2014 and later. Sand Press.", "Aarhus, Denmark, "
            "2016.", *others),
            ["Dunn, Ida. Kites. Skagen, Denmark: Sand Press, 2015.",
             "Dunn, Ida. Tails in 2014 and later. Sand Press. Aarhus, "
             "Denmark, 2016.", *others])
        # Many works of one author do not make it a list without authors.
        texts = _lines(
            "Abel, R., 2011. Kites. Wind Lett. 13, 1–9, 2011.",
            *(f"———, {year}. Kites and their\nstrings. Wind Lett. 2, {year}."
              for year in range(2012, 2017)),
            "———, 2017. The kites of 2016.", "Third part. Wind Lett. 2, 1–9.")
        self.assertEqual(len(texts), 7)
        self.assertTrue(texts[-1].startswith("Abel, R., 2017. The kites of"))
        # In a numbered list, the number begins it.
        texts = _lines(*(
            f"{number}. Abel, R. (201{number}). Kites and their strings\n"
            f"—(and tails {number}). Sand Press." for number in range(1, 7)))
        self.assertEqual(len(texts), 6)
        self.assertEqual(
            texts[0], "Abel, R. (2011). Kites and their strings —(and tails "
            "1). Sand Press.")

    def test_authors_for_a_dash(self) -> None:
        for before, entry, full in (
            # One full stop between the authors and the rest.
            ("Abel, R. 2015. Kites.", "———. 2016. Tails.",
             "Abel, R. 2016. Tails."),
            ("Abel R, Brook M (2015) Kites", "——— (2016) Tails",
             "Abel R, Brook M (2016) Tails"),
            ("Abel, Rita. 2015. Kites.", "———, and Mia Brook. 2016. Tails.",
             "Abel, Rita, and Mia Brook. 2016. Tails."),
            ("Abel, R., et al. (2015). Kites.", "———, 2016. Tails.",
             "Abel, R., et al., 2016. Tails."),
            ("Abel, R. Kites. 2015.", "——— : Tails. 2016.",
             "Abel, R.: Tails. 2016."),
            ("Abel R 2015 Kites", "———2016 Tails", "Abel R 2016 Tails"),
            # Nobody is named before, or the dash stands for something else.
            ("The kites of Skagen", "———, 2016. Tails.", "———, 2016. Tails."),
            ("Abel, R. 2015. Kites.", "— and tails.", "— and tails."),
            ("Abel, R. 2015. Kites.", "-5. Tails.", "-5. Tails."),
        ):
            with self.subTest(entry=entry):
                self.assertEqual(with_authors([before, entry]), [before, full])
        self.assertEqual(
            with_authors(["———, 2016. Tails."]), ["———, 2016. Tails."])
        # The other entries show that "Kites" is no family name.
        entries = ["Abel R. Kites. Wind Lett 2015;3:1.", "———. Tails. Wind "
                   "Lett 2016;4:2.", "Brook M, Cole S. Sand. Wind Lett 2014.",
                   "Dunn I, Ek L. Strings. Wind Lett 2013."]
        self.assertEqual(
            with_authors(entries)[1], "Abel R. Tails. Wind Lett 2016;4:2.")


if __name__ == "__main__":
    unittest.main()
