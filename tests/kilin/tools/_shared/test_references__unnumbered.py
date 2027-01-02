"""Test dividing a reference list that has no numbers.

Check lists in the styles of journals, as paragraphs and as the lines of a
page, and lines that look like the beginning of a reference and are none.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import textwrap
import unittest

from kilin.tools._shared.references import reference_entries
from tests.kilin.tools._shared._references_support import LAYOUT, pdf_page
from tests.kilin.tools._shared._support import chunk


# The same works in the styles of journals: with the year behind the authors,
# and with the year at the end.
STYLES = {
    "APA": (
        "Abel, R. T., Brook, M., & Cole, S. (2019). Kites in spring. Journal "
        "of Wind, 3(2), 45–67.",
        "Brook, M., & Dunn, I. (Eds.). (2016). The book of kites (2nd ed.). "
        "Sand Press.",
        "Kite Office. (2020, March 3). Rules for the beach. "
        "https://kites.example/rules",
        "Young, Z. (2018). Why tails flutter. Wind Letters, 7, e1003.",
    ),
    "Harvard": (
        "Abel, R.T., Brook, M., Cole, S., 2019. Kites in spring. J. Wind 3, "
        "45–67.",
        "de la Fuente, P., Ek, L., 2017. A kite for two. In: Hill, A. (Ed.), "
        "Kites and Dunes. Sand Press, Skagen, pp. 3–9.",
        "van den Berg, N., 2015. Lines of silk. Sand Press, Skagen.",
        "Young, Z., 2018. Why tails flutter. Wind Lett. 7, 12–19.",
    ),
    "Vancouver": (
        "Abel RT, Brook M, Cole S. Kites in spring. J Wind. 2019;3(2):45–67.",
        "Dunn I. The book of kites. 2nd ed. Skagen: Sand Press; 2016.",
        "Kite Office. Rules for the beach [Internet]. 2020 [cited 2023 May "
        "3]. Available from: https://kites.example/rules",
        "Young Z. Tails. Wind Lett. 2018;7:12–19.",
    ),
    "Chicago": (
        "Abel, Ruth T., Mia Brook, and Sam Cole. 2019. “Kites in Spring.” "
        "Journal of Wind 3 (2): 45–67.",
        "Castro Pérez, Luis. 2016. The Book of Kites. Skagen: Sand Press.",
        "Kite Office. 2020. “Rules for the Beach.” Accessed May 3, 2023. "
        "https://kites.example/rules.",
        "Young, Zoe, and Ada Zorn Jr. 2018. “Why Tails Flutter.” Wind Letters "
        "7: 12–19.",
    ),
    "MLA": (
        "Abel, Ruth T., et al. “Kites in Spring.” Journal of Wind, vol. 3, "
        "no. 2, 2019, pp. 45–67.",
        "Castro Pérez, Luis. The Book of Kites. Sand Press, 2016, pp. 3–9.",
        "Kite Office. “Rules for the Beach.” 2020, https://kites.example/r.",
        "Young, Zoe, and Ada Zorn. “Why Tails Flutter.” Wind Letters, vol. 7, "
        "2018, pp. 12–19.",
    ),
    "natbib": (
        "Ruth T. Abel, Mia Brook, and Sam Cole. Kites in spring. Journal of "
        "Wind, 3(2):45–67, 2019.",
        "Luis de la Fuente. A kite for two. In Kites and Dunes, pages 3–9. "
        "Sand Press, 2017.",
        "J. Hill and Øyvind Ode. Lines of silk. arXiv:2001.01234, 2020.",
        "Zoe Young. Why tails flutter. Wind Letters, 7:12–19, 2018.",
    ),
    "ACL": (
        "Ruth T. Abel, Mia Brook, and Sam Cole. 2019. Kites in spring. "
        "Journal of Wind, 3(2):45–67.",
        "Luis de la Fuente. 2017. A kite for two. In Kites and Dunes, pages "
        "3–9. Sand Press.",
        "J. Hill and Øyvind Ode. 2020. Lines of silk since 2000. Silk Lett. "
        "4, 5.",
        "Zoe Young. 2018. Why tails flutter. Wind Letters, 7:12–19.",
    ),
    "astronomy": (
        "Abel, R. T., Brook, M., & Cole, S. 2019, JWind, 3, 45",
        "de la Fuente, P., & Ek, L. 2017, A kite for two (Skagen: Sand Press)",
        "Kite Office 2020, Rules for the beach, https://kites.example/rules",
        "Young, Z. 2018, Wind Lett., 7, 12",
    ),
    "physics (Harvard)": (
        "Abel R T, Brook M and Cole S 2019 Kites in spring J. Wind 3 45–67",
        "de la Fuente P and Ek L 2017 A kite for two (Skagen: Sand Press)",
        "Young Z 2018 Why tails flutter Wind Lett. 7 12–19",
    ),
    "economics": (
        "ABEL, R. T., M. BROOK, AND S. NG (2019): “Kites in Spring,” Journal "
        "of Wind, 3, 45–67.",
        "CASTRO PÉREZ, L. (2016): The Book of Kites. Skagen: Sand Press.",
        "YOUNG, Z. AND A. ZORN (2018): “Why Tails Flutter,” Wind Letters, 7, "
        "12–19.",
    ),
    "social sciences": (
        "Abel, Ruth / Brook, Mia / Cole, Sam (2019): Kites in Spring. In: "
        "Journal of Wind 3, 45–67.",
        "Castro Pérez, L./Dunn, I. (2016): The Book of Kites. Skagen.",
        "Young, Zoe (2018): Why Tails Flutter. In: Wind Letters 7, 12–19.",
    ),
    "with months": (
        "Abel, R., Brook, M., Mar. 2019. Kites in spring. J. Wind 3, 45–67.",
        "Kolk, J. van der and Ek, L., Dec. 2017. A kite for two. Sand Press.",
        "Young, Z., July 2018. Why tails flutter. Wind Lett. 7, 12–19.",
    ),
}


def _entries(text: str) -> list[str]:
    """Return the references of a list with these lines.

    Parameters
    ----------
    text: str
        The list below its heading.

    Returns
    -------
    list[str]
        Its references.

    """

    return reference_entries(
        (chunk("a", f"Kites fly.\n\nReferences\n{text}\n"),), LAYOUT)


class TestStyles(unittest.TestCase):

    def test_every_style_as_paragraphs_and_as_lines(self) -> None:
        for style, works in STYLES.items():
            for width in (400, 90, 60, 45):
                with self.subTest(style=style, width=width):
                    lines = [
                        line for work in works for line in textwrap.wrap(
                            work, width, break_on_hyphens=False,
                            break_long_words=False)
                    ]
                    self.assertEqual(_entries("\n".join(lines)), list(works))

    def test_list_that_is_not_in_the_alphabet(self) -> None:
        for style in ("APA", "Vancouver", "Chicago"):
            with self.subTest(style=style):
                works = [STYLES[style][index] for index in (3, 1, 0)]
                self.assertEqual(_entries("\n".join(works)), works)


class TestBeginnings(unittest.TestCase):
    """Lines that could begin a reference, and do or do not."""

    def test_authors_over_several_lines(self) -> None:
        text = (
            "Abel, R., Brook, M., Cole, S., Dunn, I.,\n"
            "Ek, L., de la Fuente, P.,\n"
            "Gray, E., 2019. Kites. J. Wind 3, 4–5.\n"
            "Hill, Ada, Iris Jung, Kai Kolk,\n"
            "and Lea Moe. 2018. Sand. J. Wind 2, 3–4.\n"
        )
        self.assertEqual([entry[:8] for entry in _entries(text)],
                         ["Abel, R.", "Hill, Ad"])
        text = (
            "Abel RT, Brook M, Cole S,\nDunn I, Ek L, Fox P,\n"
            "Gray E. Kites. J Wind. 2019;3:4–5.\n"
            "Hill A, Jung I, Kolk K,\nMoe L, Ng N, Ode O.\n"
            "Sand. J Wind. 2018;2:3–4.\n"
        )
        self.assertEqual([entry[:6] for entry in _entries(text)],
                         ["Abel R", "Hill A"])

    def test_short_reference(self) -> None:
        """Its authors and its year are enough, if its title is short."""

        works = ["Abel, R. (2019). Kites in spring. J. Wind 3, 4–5.",
                 "Ek, L. (2018). Silk.", "GeoKites. (2024). Sand.",
                 "Gray, E. (2018). Tails in the sand. J. Wind 2, 3–4."]
        text = "Kites fly.\nReferences\n" + "\n".join(works)
        self.assertEqual(reference_entries((pdf_page(text),), LAYOUT), works)
        # Parts of a page are none.
        for line in ("Ek, L. (2018).", "Kites 2018.", "J. Wind 2"):
            with self.subTest(line=line):
                found = reference_entries((pdf_page("\n".join((
                    "Kites fly.", "References", *works[:2], works[3], line
                ))),), LAYOUT)
                self.assertEqual(len(found), 3)

    def test_names_without_first_names(self) -> None:
        text = (
            "Abel, R. T., & Brook, M. (2019). Kites. J. Wind 3, 4–5.\n"
            "Dunn et al. (2015). Sand. https://sand.example/dunn\n"
            "Ek, & Fox. (2024). Lines of silk\n(Version 1.2).\n"
            "Gray, E. (2018). Tails. J. Wind 2, 3–4.\n"
        )
        self.assertEqual([entry[:8] for entry in _entries(text)],
                         ["Abel, R.", "Dunn et ", "Ek, & Fo", "Gray, E."])

    def test_name_alone_on_its_line(self) -> None:
        """A wide space behind it can divide the line of a PDF."""

        text = (
            "Abel,\nR., Brook, M., 2019. Kites in spring. J. Wind 3, 4–5.\n"
            "Cole, S.,\nDunn, I., 2018. Sand in the wind. J. Wind 2, 3–4.\n"
            "Ek,\nL., Fox, P., and Gray, E., 2017. Lines. J. Wind 1, 2–3.\n"
        )
        self.assertEqual([entry[:10] for entry in _entries(text)],
                         ["Abel, R., ", "Cole, S., ", "Ek, L., Fo"])

    def test_work_without_authors(self) -> None:
        text = (
            "Abel RT, Brook M. Kites in spring. J Wind. 2019;3:4–5.\n"
            "Rules for kites on the beach, City of Skagen, 2012.\n"
            "Young Z. Tails. Wind Lett. 2018;7:12–19.\n"
            "In print since May 2018, from the publisher.\n"
        )
        entries = _entries(text)
        self.assertEqual([entry[:6] for entry in entries],
                         ["Abel R", "Rules ", "Young "])
        self.assertTrue(entries[2].endswith("the publisher."))

    def test_title_in_quotation_marks_without_authors(self) -> None:
        text = (
            "Abel, Ruth. 2019.\n“Kites in Spring.” Journal of Wind 3 (1): "
            "45–67.\n“Map of the Beach.” Kites Online,\n2017, "
            "kites.example/map.\nYoung, Zoe, and Ada Zorn. 2018. \n“Why "
            "Tails Flutter.” Wind Letters 7.\nZorn, Ada. 2016. Silk. Sand "
            "Press.\n"
        )
        for first, last in ("“”", '""', "„“", "«»", "‘’"):
            with self.subTest(first=first):
                quoted = text.replace("”", last).replace("“", first)
                self.assertEqual(
                    [entry[:10] for entry in _entries(quoted)],
                    ["Abel, Ruth", f"{first}Map of th", "Young, Zoe",
                     "Zorn, Ada."])
        # The reference has no date yet, or a sentence goes on.
        text = (
            "Abel, Ruth. Words in front of a book.\n“The Book of Kites” by "
            "Mia Brook. Sand Press, 2019.\nCole, Sam. 2017. Silk. In\n“Sand "
            "and Silk.” Sand Press.\nYoung, Zoe. 2018. Tails. Sand Press.\n"
        )
        self.assertEqual([entry[:4] for entry in _entries(text)],
                         ["Abel", "Cole", "Youn"])

    def test_sentence_that_goes_on_with_a_name_and_a_year(self) -> None:
        text = (
            "Abel, R., 2019. Kites in spring, and the winds of\n"
            "Brook, M. (1733) and others. J. Wind 3, 4–5.\n"
            "Cole, S. (1678). Sand. Sand Press\n"
            "Young, Z., 2018 and 2019. Why tails flutter. Sand Press.\n"
        )
        self.assertEqual([entry[:4] for entry in _entries(text)],
                         ["Abel", "Cole", "Youn"])

    def test_names_that_go_on_in_the_next_line(self) -> None:
        text = (
            "Abel, Ruth, and Mia\nBrook. 2019. Kites. Sand Press.\n"
            "Cole, S., Dunn, I., and V. M.-Y.\nEk. 2018. Silk. Sand Press.\n"
            "Council of Kites, Wind, and\nSand. 2016. Rules. Sand Press.\n"
            "Young, Zoe, and Ada\nZorn. 2018. Tails. Sand Press.\n"
        )
        self.assertEqual([entry[:5] for entry in _entries(text)],
                         ["Abel,", "Cole,", "Counc", "Young"])

    def test_names_in_the_middle_of_a_reference(self) -> None:
        for middle in (
            # A journal, a publisher, editors, the head of a page.
            "J. Wind Sci. 31, 1–9.",
            "Sand Press, Skagen.",
            "In:\nHill A, Jung I (eds) Kites and dunes, pp 3–9.",
            "Kites and dunes, edited by\nHill, A., Jung, I. Skagen.",
            "A letter to the\nKite Office. 2020 was windy. J. Wind 3, 4.",
            "pp. 3–9.\nMay 2024, 11(10). Journal of Wind",
            "Wind, 3, 1–9. https://doi.org/10.1000/j.\nwind.2019.1",
        ):
            with self.subTest(middle=middle):
                text = (
                    "Abel, R., 2019. Kites of the year 2000.\n"
                    f"{middle}\n"
                    "Brook, M., 2016. The book of kites. J. Wind 3, 4–5.\n"
                    "Young, Z., 2018. Why tails flutter. J. Wind 7, 8–9.\n"
                )
                self.assertEqual(
                    [entry[:6] for entry in _entries(text)],
                    ["Abel, ", "Brook,", "Young,"])

    def test_reference_behind_one_without_a_date(self) -> None:
        text = (
            "Abel, R. Notes on the beach, never printed.\n"
            "Brook, M., Ek, L., Ford, I.,\nGray, E., Hill, A., Jung, I.,\n"
            "Kolk, K., 2019. Kites in spring. J. Wind 3, 4–5.\n"
            "Young, Z. (in press). Why tails flutter. J. Wind\n"
            "Zorn, A., 2016. The book of kites. Sand Press.\n"
        )
        self.assertEqual([entry[:5] for entry in _entries(text)],
                         ["Abel,", "Brook", "Young", "Zorn,"])

    def test_end_that_is_broken_over_two_lines(self) -> None:
        # One author begins a reference only behind the end of another one.
        works = ["Young Z. Tails. Wind Lett. 2018;7: 12–19.",
                 "Abel R. Kites in spring. J Wind 2019;3(2): 45–67.",
                 "Hill A. Lines of silk. J Wind 2016;5: 8–9."]
        self.assertEqual(
            _entries("\n".join(works).replace(": ", ":\n")), works)

    def test_numbers_that_are_no_year(self) -> None:
        text = (
            "Abel RT. Kites in spring. J Wind 3, 1999–2004. In:\n"
            "Dunn I, Ek L, Fox P (eds). Skagen: Sand Press; 2019.\n"
            "Young Z. Tails. Wind Lett. 2018;7:12–19.\n"
        )
        self.assertEqual([entry[:6] for entry in _entries(text)],
                         ["Abel R", "Young "])

    def test_words_of_a_title_that_look_like_initials(self) -> None:
        text = (
            "Abel RT, Brook M. 2019.\n"
            "Vitamin D, sand and kites. J Wind 3:4–5.\n"
            "Cole S. 2018.\nVitamin K, vitamin D and wind. J Wind 2:3–4.\n"
            "Young Z. 2016.\nHepatitis B. Sand Press.\n"
        )
        self.assertEqual([entry[:6] for entry in _entries(text)],
                         ["Abel R", "Cole S", "Young "])

    def test_place_alone_on_the_last_line(self) -> None:
        text = (
            "Abel, R., 2019. Kites in spring. Sand Press,\nSkagen\n"
            "Brook, M., 2016. The book of kites. Sand Press,\nSkagen\n"
            "Young, Z., 2018. Why tails flutter. J. Wind 7, 8–9.\n"
        )
        self.assertEqual([entry[:5] for entry in _entries(text)],
                         ["Abel,", "Brook", "Young"])
        text = (
            "Abel, R. The book of kites. Sand Press.\n"
            "Cambridge, MA, 2001.\n"
            "Young, Z. Why tails flutter. J. Wind, 7:8–9, 2018.\n"
        )
        self.assertEqual([entry[:5] for entry in _entries(text)],
                         ["Abel,", "Young"])

    def test_line_out_of_its_place(self) -> None:
        """Columns can tear a few words from their line.

        """

        text = (
            "Abel RT, Brook M. Kites. J Wind. 2019;3:4–5.\n"
            "of the beach\n"
            "Cole S, Dunn I, Ek L. Sand. J Wind. 2018;2:3–4.\n"
            "Young Z. Tails. Wind Lett. 2018;7:12–19.\n"
        )
        self.assertEqual([entry[:6] for entry in _entries(text)],
                         ["Abel R", "Cole S", "Young "])

    def test_a_place_has_the_form_of_a_name(self) -> None:
        """Only a name that goes on in the alphabet begins a reference.

        """

        text = (
            "Abel, Ruth. Kites. Sand Press, 2016, pp. 3–9.\n"
            "Brook, Mia. Silk. Sand Press, 2017, pp. 8–9.\n"
            "Ek, Lea. The Kites of 2019 and Their Tails.\n"
            "{}, 2020, pp. 1–7.\n"
            "Hill, Ada. Tails. Sand Press, 2018, pp. 5–6.\n"
            "Young, Zoe. Wind. Sand Press, 2015, pp. 2–4.\n"
        )
        for place, count in (
            ("Castle, Skagen", 5), ("Fortress, Skagen", 6),
            # This one does not have the form of the other names.
            ("Ford Garden. Skagen", 5),
        ):
            with self.subTest(place=place):
                self.assertEqual(len(_entries(text.format(place))), count)
        # In a list without an order, no name decides.
        lines = text.format("Fortress, Skagen").splitlines()
        mixed = "\n".join([lines[5], lines[4], *lines[:4], ""])
        self.assertFalse(any(
            entry.startswith("Fort") for entry in _entries(mixed)))

    def test_name_inside_a_title(self) -> None:
        text = (
            "Abel, Ruth. “Kites.” J. Wind, vol. 2, 2016, pp. 3–9.\n"
            "Ek, Lea. “The summer of 2019 with\n"
            "Ford, Ida.” J. Wind, vol. 3, 2020, pp. 3–9.\n"
            "Young, Zoe. “Tails.” J. Wind, vol. 4, 2018, pp. 5–6.\n"
        )
        self.assertEqual([entry[:4] for entry in _entries(text)],
                         ["Abel", "Ek, ", "Youn"])

    def test_names_that_can_stand_in_two_places_of_the_alphabet(self):
        text = "".join(
            f"{name}. “Kites.” J. Wind, vol. {n}, 2016, pp. 3–9.\n"
            for n, name in enumerate((
                "Ágó, Éva", "Abel, Ruth", "Ek, Lea", "de la Fuente, Pia",
                "Hill, Ada", "van den Berg, Noa", "Young, Zoe", "Øst, Ida",
                "Ågren, Pål",
            ), start=1)
        )
        self.assertEqual(len(_entries(text)), 9)

    def test_several_full_names_begin_a_reference_in_any_order(self) -> None:
        text = (
            "Zoe Young, Ada Zorn, and Ida Ford. Tails. In Sand, pages 3–9.\n"
            "Wind Press, 2018, pages 3–9.\n"
            "Ruth Abel, Mia Brook, and Sam Cole. Kites. In Sand, 2019, "
            "pages 1–2.\n"
            "Lea Ek, Ina Dunn, and Ada Hill. Silk. In Sand, 2016, pages "
            "5–6.\n"
        )
        self.assertEqual([entry[:4] for entry in _entries(text)],
                         ["Zoe ", "Ruth", "Lea "])

    def test_a_few_numbers_do_not_make_a_numbered_list(self) -> None:
        text = (
            "Abel, R., 2019. Kites in spring. J. Wind 3,\n"
            "53. https://doi.org/10.1000/wind.3\n"
            "Brook, M., 2016. The book of kites. J. Wind 4, 5–6.\n"
            "Young, Z., 2018. Why tails flutter. J. Wind 7, 8–9.\n"
        )
        entries = _entries(text)
        self.assertEqual(len(entries), 3)
        self.assertIn("J. Wind 3, 53. https", entries[0])
        alone = _entries(text.replace("53. https://doi.org/10.1000/wind.3",
                                      "53."))
        self.assertEqual(len(alone), 3)
        self.assertTrue(alone[0].endswith("J. Wind 3, 53."))

    def test_references_that_begin_with_titles_split_at_their_ends(self):
        text = (
            "The kite in spring and its tail. Journal of Wind 3, 2019.\n"
            "A book of kites for the whole\nfamily. Sand Press, 2016.\n"
            "Why tails flutter on some days. Wind Letters 7, 2018.\n"
            "https://doi.org/10.1000/wind.7\n"
        )
        entries = _entries(text)
        self.assertEqual([entry[:6] for entry in entries],
                         ["The ki", "A book", "Why ta"])
        self.assertTrue(entries[2].endswith("wind.7"))


if __name__ == "__main__":
    unittest.main()
