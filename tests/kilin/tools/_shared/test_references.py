"""Test finding a reference list by its heading, and its entries.

Check numbered lists, two-column layouts that print the numbers apart from
the entries, and lists in an author-year style, independently of any
registered tool's configuration.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from itertools import product
import time
import unittest

from kilin.tools._shared.references import (
    _accents_joined,
    ReferenceList,
    joined_text,
    numbered_reference_entries,
    reference_entries,
    reference_lines,
    reference_lists,
)
from tests.kilin.tools._shared._references_support import (
    LAYOUT,
    NAMES,
    NUMBERED,
    pdf_page,
)
from tests.kilin.tools._shared._support import chunk


ENTRY = "Smith, J. A study of cells in culture. Nature 1, 2-3 (2019)."
TWO_COLUMN = """References
1.
2.
Smith, J. A study of cells in
culture. Nature 1, 2-3 (2019).
Lee, K. & Kim, H. Another study of tis-
sue samples. Science 4, 5-6 (2020).
https://doi.org/10.1000/xyz123
Wu, X. A third study about imaging. Cell 7, 8-9 (2021).
"""


class TestReferenceList(unittest.TestCase):
    """Find the reference list by its heading."""

    def test_no_heading_gives_empty_list(self) -> None:
        passages = (chunk("a", "Introduction\nNo list here.\n"),)
        self.assertEqual(reference_lists(passages, LAYOUT), [])
        self.assertEqual(reference_entries(passages, LAYOUT), [])

    def test_last_heading_wins_across_passages(self) -> None:
        passages = (
            chunk("a", "References\nCited in the intro, not a list.\n"),
            chunk("b", f"## Bibliography\n{ENTRY}\n", line=3),
        )
        self.assertEqual(reference_entries(passages, LAYOUT), [ENTRY])

    def test_heading_variants(self) -> None:
        for heading in (
            "References",
            "REFERENCES:",
            "# Literature cited",
            "Works Cited",
            "Bibliography",
            "Bibliographical references",
            "Literature",
            "LITERATURE:",
            "7. Literature",
        ):
            with self.subTest(heading=heading):
                passages = (chunk("a", f"{heading}\n{ENTRY}\n"),)
                self.assertEqual(
                    reference_entries(passages, LAYOUT), [ENTRY]
                )

    def test_headings_of_journals(self) -> None:
        """A heading can have a number, and space between its letters.

        """

        for heading, label in (
            ("8. References", "8. References"),
            ("2.4. References", "2.4. References"),
            ("7 References", "7 References"),
            ("VI. REFERENCES", "VI. REFERENCES"),
            ("**References:**", "References"),
            ("Reference list", "Reference list"),
            ("REFERENCES CITED", "REFERENCES CITED"),
            ("List of References", "List of References"),
            ("References and further reading",
             "References and further reading"),
            ("RE FE RENCES", "REFERENCES"),
            ("RE FE RENCES AND N OT ES", "REFERENCES AND NOTES"),
            ("Supplementary R E F E R E N C E S",
             "Supplementary REFERENCES"),
        ):
            with self.subTest(heading=heading):
                passages = (chunk("a", f"Text.\n{heading}\n{ENTRY}\n"),)
                (found,) = reference_lists(passages, LAYOUT)
                self.assertEqual(found.heading, label)
                self.assertEqual([e.text for e in found.entries], [ENTRY])
                self.assertEqual(joined_text(found.body).strip(), "Text.")
        for line in ("2 references", "See the references", "9. References to",
                     "Preferences", "* References", "Re: fences"):
            with self.subTest(line=line):
                passages = (chunk("a", f"Text.\n{line}\n{ENTRY}\n"),)
                self.assertEqual(reference_lists(passages, LAYOUT), [])

    def test_literature_counts_without_another_heading(self) -> None:
        """A section about the work of others can have this name as well."""

        text = (f"Kites.\n2. Literature\nThey fly.\nReferences\n{ENTRY}\n")
        (found,) = reference_lists((chunk("a", text),), LAYOUT)
        self.assertEqual(found.heading, "References")
        self.assertIn("2. Literature", joined_text(found.body))
        text = ("Kites.\n2. Literature\nAbel (2019) has written about kites "
                "that fly.\nBrook has more of them.\n")
        self.assertEqual(reference_lists((chunk("a", text),), LAYOUT), [])

    def test_heading_among_thousands_of_empty_lines(self) -> None:
        """The boxes of a PDF can be empty, and pages begin with a form feed.

        """

        empty = "\n" * 2000
        text = f"Kites.{empty}They fly.\n\fReferences\n{empty}{ENTRY}\n"
        start = time.perf_counter()
        (found,) = reference_lists((pdf_page(text),), LAYOUT)
        self.assertLess(time.perf_counter() - start, 2)
        self.assertEqual([entry.text for entry in found.entries], [ENTRY])
        self.assertEqual(joined_text(found.body).split(),
                         ["Kites.", "They", "fly."])

    def test_number_of_a_page_above_the_heading(self) -> None:
        text = f"Text.\n12\nReferences\n{ENTRY}\n"
        (found,) = reference_lists((chunk("a", text),), LAYOUT)
        self.assertEqual(found.heading, "References")

    def test_max_characters_cuts_the_list(self) -> None:
        passages = (chunk("a", f"References\n{ENTRY}\n{ENTRY}\n"),)
        for limit, expected in ((1000, [ENTRY] * 2), (len(ENTRY) + 1, [ENTRY]),
                                # The limit counts from the end of the
                                # heading, its newline included.
                                (len(ENTRY), [ENTRY[:-1]])):
            with self.subTest(limit=limit):
                layout = replace(LAYOUT, max_characters=limit)
                self.assertEqual(
                    reference_entries(passages, layout), expected
                )


class TestReferenceLines(unittest.TestCase):
    """Tell where the lists of a text stand, without reading them."""

    def test_lines_with_and_without_a_heading(self) -> None:
        entries = "".join(
            f"{number}. Smith, J. Cells. Nature {number}, 2-3 (2019).\n"
            for number in range(1, 6))
        for text, lines in (
            ("No list.\n", []),
            ("Text.\n\n\n## References\n\nA\nB\n", [(4, 7)]),
            ("Text.\n\nReferences\nA\nAcknowledgements\nWe thank.\n",
             [(3, 4)]),
            (f"Text.\n\n{entries}\nText again.\n", [(3, 7)]),
            (f"References\n{entries}Supplementary references\n{entries}",
             [(1, 6), (7, 12)]),
        ):
            with self.subTest(text=text[:40]):
                self.assertEqual(reference_lines(text), lines)


class TestReferenceBody(unittest.TestCase):
    """Give the text that cites a list, without the list."""

    def test_cut_before_the_last_heading(self) -> None:
        passages = (
            chunk("a", "Introduction\nCells grow [1].\n"),
            chunk("b", f"Results hold [2].\nReferences\n1. {ENTRY}\n",
                  line=3),
            chunk("c", f"2. {ENTRY}\n", line=6),
        )
        body = reference_lists(passages, LAYOUT)[-1].body
        self.assertEqual(len(body), 2)
        self.assertEqual(body[1].text, "Results hold [2].\n")
        self.assertEqual((body[1].start_line, body[1].end_line), (3, 4))

    def test_heading_in_a_table_of_contents(self) -> None:
        """What stands below it is the paper, and no list."""

        contents = ("Contents\nIntroduction\nReferences\nAppendix of knots\n"
                    "Kites fly in spring [1], and we count them here.\n")
        for between in ("", "References\n"):
            text = f"{contents}{between}Cells grow [2].\n"
            passages = (chunk("a", f"{text}References\n1. {ENTRY}\n"
                              f"2. {ENTRY}\n3. {ENTRY}\n"),)
            with self.subTest(between=between):
                found = reference_lists(passages, LAYOUT)
                self.assertEqual([len(item.entries) for item in found], [3])
                self.assertEqual(joined_text(found[0].body), text)

    def test_heading_at_passage_start_drops_it(self) -> None:
        passages = (
            chunk("a", "Text [1].\n"),
            chunk("b", f"References\n1. {ENTRY}\n", line=2),
        )
        self.assertEqual(
            reference_lists(passages, LAYOUT)[-1].body, passages[:1]
        )


class TestReferenceEntries(unittest.TestCase):
    """Split the reference list into the entries it prints."""

    def test_numbered_list_splits_at_numbers_and_stops(self) -> None:
        entries = reference_entries((chunk("a", NUMBERED),), LAYOUT)
        self.assertEqual(len(entries), 5)
        self.assertTrue(entries[0].startswith("Smith, J. A study"))
        self.assertTrue(entries[3].startswith("Rossi, M."))
        self.assertTrue(entries[4].startswith("Garcia, L."))
        self.assertFalse(any("Not a reference" in e for e in entries))

    def test_numbers_of_other_journals(self) -> None:
        """Each of these numbers begins an entry, as "1. " does.

        """

        works = (
            "A. Smith and B. Lee, Phys. Rev. 24, 156\n(1970).",
            "Ö. Wu, Optics in\n3D Space,\n3rd ed. (Springer, Berlin, 1989).",
            "D. Ode, E. Gray, F. Brown, and G. Black, Opt. Express 9, 3\n"
            "(2001); H. White, Opt. Lett. 4, 5 (1999).",
            "I. Green, The heat of cells, https://example.org/heat (on\n"
            "6 June 2019).",
            "K. Garcia, Nat. Phys. 7, 527 (2011).",
        )
        whole = [" ".join(work.split()) for work in works]
        for number in ("({}) ", "({})", "{} ", "{}", "{}.", "{})", "[{}]",
                       "{}. "):
            for count in (2, 5):
                with self.subTest(number=number, count=count):
                    text = "References\n17\n" + "\n".join(
                        number.format(n) + work
                        for n, work in enumerate(works[:count], start=1)
                    )
                    (found,) = reference_lists((chunk("a", text),), LAYOUT)
                    self.assertEqual(
                        [(e.number, e.printed, e.text)
                         for e in found.entries],
                        [(n, True, work) for n, work
                         in enumerate(whole[:count], start=1)],
                    )

    def test_numbers_before_names_with_small_letters(self) -> None:
        text = (
            "References\n1 van den Berg, M. A study of cells. Cell 1, 2 "
            "(2019).\n2 de la Tour, O. A study of tissue. Cell 3, 4 (2020).\n"
        )
        (found,) = reference_lists((chunk("a", text),), LAYOUT)
        self.assertEqual([(e.number, e.text[:6]) for e in found.entries],
                         [(1, "van de"), (2, "de la ")])

    def test_numbers_without_a_space(self) -> None:
        # Where the numbers are narrow, one with three digits touches the
        # name. What begins with a small letter or a digit is no name.
        for first, form in ((98, "{}. "), (98, "[{}] "), (1, "{}. ")):
            narrow = form.strip()
            works = [f"{name}, R. Kites, strings, and the height of\n"
                     f"{first + 1}.5 or {first + 1}.m of sand. J. Wind "
                     f"{number}, 4–5 (201{number})."
                     for number, name in enumerate(
                         ("Abel", "Brook", "C. Cole", "D’Ahl", "Ek"))]
            text = "References\n" + "".join(
                f"{(form if number < 2 else narrow).format(first + number)}"
                f"{work}\n" for number, work in enumerate(works))
            with self.subTest(form=form, first=first):
                (found,) = reference_lists((chunk("a", text),), LAYOUT)
                self.assertEqual(
                    [(entry.number, entry.text) for entry in found.entries],
                    [(first + number, " ".join(work.split()))
                     for number, work in enumerate(works)])

    def test_only_one_kind_of_number_begins_an_entry(self) -> None:
        text = (
            "References\n1. Lee, B. A study of stairs over one or\n"
            "2 Miles. Walking 12, 3–4 (2019).\n"
            "2. Smith, J. Shoes for stairs. Walking 13, 5–6 (2020).\n"
        )
        (found,) = reference_lists((chunk("a", text),), LAYOUT)
        self.assertEqual([(e.number, e.text[:5]) for e in found.entries],
                         [(1, "Lee, "), (2, "Smith")])

    def test_a_missing_number_does_not_join_the_rest(self) -> None:
        text = "References\n" + "".join(
            f"{n} A. Smith, J. Phys. Chem. {n}, 15{n} (197{n}).\n"
            for n in (1, 2, 3, 5, 6)
        )
        (found,) = reference_lists((chunk("a", text),), LAYOUT)
        self.assertEqual([e.number for e in found.entries], [1, 2, 3, 5, 6])

    def test_numbers_that_stand_alone_without_a_mark(self) -> None:
        """Columns can tear numbers from their entries, also the first.

        """

        text = (
            "References\n1\n"
            "Lee B, Wu C. A study of cells. Cell 2019; 1: 2–3.\n"
            "2  Smith J, Ode D. A study of tissue. Cell 2020; 3: 4–5.\n"
            "417\n"
            "Gray E, Hill F. A study of fibres. Cell 2021; 5: 6–7.\n"
            "3\n4\n"
            "Rossi M, Ek N. A study of muscle. Cell 2022; 7: 8–9.\n"
            "5\n"
            "5  Young Z, Ali K. A study of bone. Cell 2023; 9: 10–11.\n"
            "6  Zhou Y, Berg L. A study of skin. Cell 2024; 11: 12–13.\n"
        )
        (found,) = reference_lists((chunk("a", text),), LAYOUT)
        self.assertEqual(
            [(e.number, e.printed, e.text[:4]) for e in found.entries],
            [(1, True, "Lee "), (2, True, "Smit"), (3, True, "Gray"),
             (4, True, "Ross"), (5, True, "Youn"), (6, True, "Zhou")],
        )

    def test_other_numbers_have_to_begin_a_list(self) -> None:
        """A line that begins with a number is not enough.

        """

        for text in (
            # Parts of entries, in a list that has no numbers.
            "Lee, B. (2019). Ten thousand steps and\n"
            "1 Mile of stairs. Walking, 12, 3–4.\n"
            "Smith, J. (2020). Shoes for 1 or\n"
            "2 Miles of stairs. Walking, 13, 5–6.\n",
            # Numbers that do not go on.
            "1 Mile of stairs. Walking 12, 3–4 (2019).\n"
            "9 Lives of a cat. Walking 13, 5–6 (2020).\n",
        ):
            with self.subTest(text=text[:20]):
                (found,) = reference_lists(
                    (chunk("a", "References\n" + text),), LAYOUT)
                self.assertEqual(len(found.entries), 2)
                self.assertFalse(any(e.printed for e in found.entries))
                self.assertIn("1 Mile of stairs", found.entries[0].text)

    def test_items_that_word_or_markdown_numbers(self) -> None:
        """Each item is an entry. Its number is the place in the list.

        """

        for mark in ("- ", "* ", "• "):
            for gap in ("\n", "\n\n"):
                with self.subTest(mark=mark, gap=gap):
                    text = "## References\n\n" + gap.join((
                        f"{mark}Lee, B. A study that goes on\n"
                        "  below its first line. Cell 1, 2 (2019).",
                        f"{mark}Smith, J. In 2016. A dated title.\n"
                        "  Science 3, 4 (2018).\n  - A remark. 2019.",
                        f"{mark}Wu, X. arXiv:2001.01234 [cs.LG] 2020",
                    ))
                    (found,) = reference_lists((chunk("a", text),), LAYOUT)
                    self.assertEqual(
                        [(e.number, e.printed, e.text[:8])
                         for e in found.entries],
                        [(1, False, "Lee, B. "), (2, False, "Smith, J"),
                         (3, False, "Wu, X. a")],
                    )
                    self.assertTrue(found.entries[1].text.endswith("2019."))

    def test_page_on_a_line_of_its_own(self) -> None:
        """The page of an article can stand alone on the next line.

        """

        for before, page, expected in (
            # Physical Society of Japan: volume, year, page.
            ("Nat. Phys. 7 (2011)", "527.", "Nat. Phys. 7 (2011) 527."),
            # Astronomy: year, journal, volume, page.
            ("2016, J. Colloid Interface Sci., 461,", "99701",
             "2016, J. Colloid Interface Sci., 461, 99701"),
            # Three digits could also be the number of a page.
            ("2019, Kite Lett., 75,", "594", "2019, Kite Lett., 75, 594"),
            ("Kite Lett., 2019, 75,", "594", "Kite Lett., 2019, 75, 594"),
            ("Kite Lett 2019;75(2):", "594.", "Kite Lett 2019;75(2): 594."),
        ):
            for gap in ("\n", "\n\n"):
                with self.subTest(before=before, gap=gap):
                    text = (
                        f"References\n1. Lee, B. A study. {before}{gap}{page}"
                        "\n2. Smith, J. Another study of it. Cell 3 (2018) "
                        "4.\n"
                    )
                    (found,) = reference_lists((chunk("a", text),), LAYOUT)
                    self.assertEqual(
                        [e.text for e in found.entries],
                        [f"Lee, B. A study. {expected}",
                         "Smith, J. Another study of it. Cell 3 (2018) 4."],
                    )

    def test_number_of_a_page_is_not_the_page_of_an_article(self) -> None:
        text = (
            "References\n1. Lee, B. A study. J. Colloid Interface Sci. 461,\n"
            "12\n99701 (2016).\n2. Smith, J. A study. Nature 1, 2-3 (2019)\n"
            "13\n3. Wu, X. A third study of cells. Cell 7, 8-9 (2021).\n"
        )
        self.assertEqual(reference_entries((chunk("a", text),), LAYOUT), [
            "Lee, B. A study. J. Colloid Interface Sci. 461, 99701 (2016).",
            "Smith, J. A study. Nature 1, 2-3 (2019)",
            "Wu, X. A third study of cells. Cell 7, 8-9 (2021).",
        ])

    def test_number_below_a_whole_entry_is_no_page(self) -> None:
        text = (
            "References\n1.\nLee, B. A study of cells. Nature 1, 2-3 (2019)\n"
            "2.\nSmith, J. A study of tissue. Nature 4, 5-6 (2020)\n"
        )
        entries = numbered_reference_entries((chunk("a", text),), LAYOUT)
        self.assertEqual([(e.number, e.printed, e.text[-6:])
                          for e in entries],
                         [(1, True, "(2019)"), (2, True, "(2020)")])

    def test_two_column_list_splits_at_entry_ends(self) -> None:
        entries = reference_entries((chunk("a", TWO_COLUMN),), LAYOUT)
        self.assertEqual(
            entries,
            [
                "Smith, J. A study of cells in culture. Nature 1, 2-3 "
                "(2019).",
                "Lee, K. & Kim, H. Another study of tissue samples. "
                "Science 4, 5-6 (2020). https://doi.org/10.1000/xyz123",
                "Wu, X. A third study about imaging. Cell 7, 8-9 (2021).",
            ],
        )

    def test_page_furniture_is_dropped(self) -> None:
        running = "J. Smith et al. Journal 35 (2026)"
        text = (
            f"{running}\nIntro.\n{running}\nReferences\n"
            "Smith, J. A study of cells. Nature 1, 2-3 (2019).\n"
            "12\n– 31 –\n- 32 -\n"
            f"{running}\n"
            "PLOS ONE | https://doi.org/10.1371/x\n"
            "Lee, K. Another study of tissue. Science 4, 5-6 (2020).\n"
            "3 / 25\n"
            "Too short (2021).\n"
        )
        self.assertEqual(
            reference_entries((chunk("a", text),), LAYOUT),
            [
                "Smith, J. A study of cells. Nature 1, 2-3 (2019).",
                "Lee, K. Another study of tissue. Science 4, 5-6 (2020).",
            ],
        )

    def test_words_that_stand_alone(self) -> None:
        """Many books can have the same publisher on their last line."""

        for end in ("Press.", "Sand Press."):
            works = [f"{name}, R. (201{number}). Kites of the north, and a "
                     f"wind from the sea. Skagen: {end}"
                     for number, name in enumerate(
                         ("Abel", "Brook", "Cole", "Dunn", "Ek"), start=1)]
            text = "References\n" + "".join(
                work.replace(f" {end}", f"\n{end}\n") for work in works)
            with self.subTest(end=end):
                self.assertEqual(
                    reference_entries((chunk("a", text),), LAYOUT), works)

    def test_years_that_stand_alone(self) -> None:
        # In narrow columns, many references can have the same last line. It
        # is no running head, as the name of a journal on each page is.
        for year in ("(2016).", "2016.", "(2016)", "2016;"):
            works = [f"{name}, R. Kites of the north. J. Wind {number}, 4–5 "
                     f"{year}" for number, name in enumerate(
                         ("Abel", "Brook", "Cole", "Dunn", "Ek"), start=1)]
            text = "References\n" + "The Wind\n".join(
                f"{number}. {work}\n".replace(f" {year}", f"\n{year}")
                for number, work in enumerate(works, start=1))
            with self.subTest(year=year):
                self.assertEqual(
                    reference_entries((chunk("a", text),), LAYOUT), works)

    def test_layout_thresholds_are_the_callers(self) -> None:
        # With fewer numbered lines than required, entries split at their
        # ends instead; a high word minimum drops every entry.
        passages = (chunk("a", NUMBERED),)
        strict = replace(LAYOUT, numbered_entries_min=50)
        self.assertEqual(len(reference_entries(passages, strict)), 5)
        long_only = replace(LAYOUT, entry_min_words=50)
        self.assertEqual(reference_entries(passages, long_only), [])

    def test_year_and_pages_end_an_entry(self) -> None:
        # Two-column layout: the lone numbers force splitting at entry
        # ends, and "2016, 160422." or "1995; 289–300." end an entry.
        text = (
            "References\n1.\n2.\n3.\n"
            "Ji GJ, Yu Y. Decreased network efficiency in epilepsy.\n"
            "Radiology 2016, 160422.\n"
            "Liu Y, Liang M. Disrupted small-world networks in\n"
            "schizophrenia. Brain 2008, 131, 945–961. PMID: 18299296\n"
            "Benjamini Y, Hochberg Y. Controlling the false discovery\n"
            "rate. J Royal Stat Soc 1995; 289–300.\n"
        )
        entries = reference_entries((chunk("a", text),), LAYOUT)
        self.assertEqual(len(entries), 3)
        self.assertTrue(entries[1].startswith("Liu Y"))

    def test_author_year_entries_start_at_their_head(self) -> None:
        # APA entries end with volume and pages, which end no entry; the
        # next "Surname, I. ... (year)" line starts one, but not a wrapped
        # author list, before the entry has its year.
        text = (
            "References\n"
            "Lee, B., Wu, C., Ode, D., Gray, E., Brown, F., Black, G.,\n"
            "White, H., & Green, I. (2019). Networks. Nature, 521,\n"
            "436–444.\n"
            "Smith, J. A., & Lee, B. (2020a). Graphs of brains in\n"
            "health and disease. Brain, 12, 3–4.\n"
            "van den Heuvel, M. P. (2011). Rich clubs. J Neurosci, 31.\n"
        )
        entries = reference_entries((chunk("a", text),), LAYOUT)
        self.assertEqual(len(entries), 3)
        self.assertTrue(entries[0].endswith("Nature, 521, 436–444."))
        self.assertTrue(entries[1].startswith("Smith, J. A., & Lee"))
        self.assertTrue(entries[2].startswith("van den Heuvel"))

    def test_short_author_year_list_keeps_titles_with_authors(self) -> None:
        # A date at the end of the author line must not end an eLife
        # entry, even when there are fewer than five references.
        text = (
            "References\n"
            "Bates AS, Costa M. 2020.\n"
            "A long article on brain science in eLife volume 9.\n"
            "Claudi F, Petrucco L. 2019.\n"
            "A research tool for neuroscience atlases in JOSS.\n"
            "Hunter JD. 2007.\n"
            "Matplotlib for scientific graphics in CiSE volume 9.\n"
        )
        entries = numbered_reference_entries((chunk("a", text),), LAYOUT)
        self.assertEqual([(e.number, e.printed) for e in entries],
                         [(1, False), (2, False), (3, False)])
        self.assertIn("A long article", entries[0].text)
        self.assertNotIn("Claudi", entries[0].text)
        self.assertIn("A research tool", entries[1].text)
        self.assertIn("Matplotlib", entries[2].text)

        # A two-entry author-year list needs the same protection.
        two = "References\n" + "\n".join(text.splitlines()[1:5])
        self.assertEqual(
            len(numbered_reference_entries((chunk("a", two),), LAYOUT)),
            2,
        )

    def test_wrapped_author_headers_remain_one_reference(self) -> None:
        """The first line of wrapped authors must start the entry.

        """

        for text, expected in (
            (
                "References\n"
                "Adams, A. (2018). An overview of computational science. "
                "Journal 1, 2.\n"
                "Brown, A., Clark, B.,\n"
                "Ford, C., & Green, D. (2019). Research on microscopy. "
                "Journal 3, 4.\n"
                "Cole, C. (2020). A different experimental study. "
                "Journal 5, 6.\n",
                ("Adams, A.", "Brown, A., Clark, B., Ford, C.",
                 "Cole, C."),
            ),
            (
                "References\n"
                "Adams, A. (2018). A scientific overview. Journal 1, 2.\n"
                "Brown, A., Clark, B.\n"
                "Ford, C., & Green, D. (2019). A new study. Journal 3, 4.\n"
                "Cole, C. (2020). Another study. Journal 5, 6.\n",
                ("Adams, A.", "Brown, A., Clark, B. Ford, C.", "Cole, C."),
            ),
            (
                "References\n"
                "Adams AA. 2018. A scientific review in biology. J 1:2.\n"
                "Brown AB, Clark CD,\n"
                "Ford EF, Green GH. 2019. Findings about microscopy. "
                "J 3:4.\n"
                "Cole CC. 2020. A separate research article. J 5:6.\n",
                ("Adams AA", "Brown AB, Clark CD, Ford EF", "Cole CC"),
            ),
        ):
            with self.subTest(expected=expected):
                entries = numbered_reference_entries(
                    (chunk("a", text),), LAYOUT
                )
                self.assertEqual(len(entries), 3)
                self.assertTrue(all(not e.printed for e in entries))
                for entry, head in zip(entries, expected):
                    self.assertTrue(entry.text.startswith(head), entry.text)
                self.assertNotIn("Brown", entries[0].text)
                self.assertNotIn("Cole", entries[1].text)

    def test_year_in_title_is_not_author_year_header(self) -> None:
        # A year after the title is a standard reference-list end, not
        # evidence that all entries should be split only at their heads.
        text = (
            "References\n"
            "Smith, J. A study of cells. Nature 1, 2-3 (2019).\n"
            "Lee, K. A study of tissue. Science 4, 5-6 (2020).\n"
            "Short fragment (2021).\n"
        )
        entries = reference_entries((chunk("a", text),), LAYOUT)
        self.assertEqual(len(entries), 2)
        self.assertTrue(entries[1].endswith("(2020)."))

    def test_elife_list(self) -> None:
        # eLife: "Surname II, ... YEAR." heads, the year ending a line of
        # authors, numbers broken off PMIDs, DOIs and page ranges, a page
        # footer, accents printed apart, and an organisation as author.
        text = (
            "References\n"
            "Ascoli GA, Donohue DE, Halavi M. 2007. NeuroMorpho.Org: a\n"
            "resource. J Neurosci 27:9247–9251. PMID: 1772\n"
            "8438\n"
            "Claudi F, Petrucco L. 2020. BrainGlobe atlas API. JOSS 5:2668.\n"
            "DOI: https://doi.org/10.21105/joss.\n"
            "02668\n"
            "Fu¨ rth D, Vaissie` re T, Carle´ n M. 2018. An interactive\n"
            "framework. Nat Neurosci 21:139–149.\n"
            "Kluyver T, Pe´ rez F. 2016. Jupyter Notebooks. IOS. p. 87–\n"
            "90.\n"
            "Lein ES, Hawrylycz MJ, Ao N, Ayres M, Dee NR, et al. 2007.\n"
            "Genome-wide atlas of gene expression. Nature 445:168–176.\n"
            "15 of 16Tools and resources\n"
            "The pandas development team. 2020. Pandas. Zenodo. 1.2.3.\n"
            "Yaoyao H. 2020. BrainMesh: a Matlab GUI. Github. 3.0.\n"
        )
        entries = numbered_reference_entries((chunk("a", text),), LAYOUT)
        self.assertEqual(
            [(e.number, e.printed, e.text.split(".")[0]) for e in entries],
            [(1, False, "Ascoli GA, Donohue DE, Halavi M"),
             (2, False, "Claudi F, Petrucco L"),
             (3, False, "Fürth D, Vaissière T, Carlén M"),
             (4, False, "Kluyver T, Pérez F"),
             (5, False,
              "Lein ES, Hawrylycz MJ, Ao N, Ayres M, Dee NR, et al"),
             (6, False, "The pandas development team"),
             (7, False, "Yaoyao H")],
        )
        self.assertIn("PMID: 17728438", entries[0].text)
        self.assertIn("joss.02668", entries[1].text)
        self.assertTrue(entries[3].text.endswith("p. 87–90."))
        self.assertIn("Genome-wide atlas", entries[4].text)

    def test_accents_printed_before_or_after_their_letter(self) -> None:
        for printed, name in {
            "Fu¨ rth": "Fürth", "Bostr¨om": "Boström",
            "¨Osterberg": "Österberg", "J¨a¨askel¨ainen": "Jääskeläinen",
            "Rı´o": "Río", "R´ıo": "Río", "Garc´ıa": "García",
            "Fern´andez": "Fernández", "Investigaci´on": "Investigación",
            "Milic´, V": "Milic´, V", "Juri´c": "Jurić", "Qu´ebec": "Québec",
            "Woz´niak": "Woźniak", "´Ecole": "École", "Tama´s": "Tamás",
            "Carle` re": "Carlère", "Carl`ere": "Carlère",
            "Mun˜oz": "Muñoz", "Mu˜noz": "Muñoz", "Caama˜no": "Caamaño",
            "Sa˜o": "São", "S˜ao": "São",
            "Franc¸ois": "François", "Fran¸cois": "François",
            # These are no accents.
            "Alzheimer´s": "Alzheimer´s", "Pick`s": "Pick`s",
            "5´UTR": "5´UTR", "`Omics": "`Omics",
        }.items():
            with self.subTest(printed=printed):
                self.assertEqual(_accents_joined(printed), name)

    def test_end_in_the_style_of_chemists(self) -> None:
        """Year, volume, page: it divides a list without its numbers."""

        works = [f"R. {name}, Kite Lett., 201{number}, {number}, {number}0–"
                 f"{number}9." for number, name in enumerate(
                     ("Abel", "Brook", "Cole", "Dunn", "Ek"), start=1)]
        for numbers in ("1.\n2.\n3.\n4.\n5.\n", ""):
            text = f"References\n{numbers}" + "\n".join(works)
            with self.subTest(numbers=numbers):
                self.assertEqual(
                    reference_entries((pdf_page(text),), LAYOUT), works)

    def test_address_that_ends_a_line_behind_its_first_word(self) -> None:
        works = ("Abel, R. (2019). Kites. https://kites.example/abel",
                 "M. Brook, Sand, 2018. http://kites.example/brook",
                 "Cole, S. (2017). Silk. https://kites.example/cole")
        for numbers in (("", "", ""), ("1. ", "2. ", "3. ")):
            text = "References\n" + "\n".join(
                number + work.replace("://", mark) for number, work, mark in
                zip(numbers, works, (":\n//", ":\n//", ":/\n/")))
            with self.subTest(numbers=numbers):
                self.assertEqual(
                    reference_entries((pdf_page(text),), LAYOUT), list(works))
        # The last reference ends with such a line, and a long text follows.
        lines = [f"The office has counted the kites of beach {number} since"
                 for number in range(12)]
        text = "\n".join(("References", *works[:2], works[2].replace(
            "://", ":\n//"), *lines))
        self.assertEqual(
            reference_entries((pdf_page(text),), LAYOUT), list(works))

    def test_address_whose_end_stands_on_the_next_line(self) -> None:
        """A reference ends with it, though its last word says nothing."""

        for address in ("https://doi.org/10.1000/\nkites.abel",
                        "http://kites.example/\n2019/rules.asp",
                        "https://kites.example/data-\nof-abel"):
            works = (f"Abel, R. (2019). Kites. {address}",
                     "Brook M. Sand, 2018. Sand Press.",
                     "Cole, S. (2017). Silk. Sand Press.")
            text = "\n".join(("References", *works))
            with self.subTest(address=address):
                self.assertEqual(
                    reference_entries((pdf_page(text),), LAYOUT),
                    [work.replace("\n", "") for work in works])

    def test_numbers_of_the_lines_of_a_draft(self) -> None:
        """Each line of a manuscript can have a number, which is no page."""

        works = (
            "Abel, R. (2019). Kites and sand. Journal of Wind, 5, ¶122–131.",
            "Brook, M. (2018). Silk. J Wind. 2018;4(2):111–¶120.",
            "Cole, S. (2017). Silk and sand. https://doi.org/10.1000/¶silk.7",
            "Dunn, S. (2016). Wool. Journal of Wind, 8, 2–9. PMID: 177284",
            "Ek, R. (2015). Kites that ¶fly. Journal of Wind, 11, 155–164.",
            "Falk, R. (2014). Kites and wool. Journal of Wind, 12, ¶166–175.")
        lines = [line.rstrip() for work in works for line in work.split("¶")]
        for first, step, behind in product(
                (7, 594), (1, 2, 5), (False, True)):
            text = ["References"]
            for row, line in enumerate(lines):
                number = [str(first * step + row)] * (row % step == 0)
                text += [line, *number] if behind else [*number, line]
            with self.subTest(first=first, step=step, behind=behind):
                self.assertEqual(
                    reference_entries(
                        (pdf_page("\n".join(text)),), LAYOUT),
                    [work.replace("¶", "") for work in works])

    def test_pages_that_stand_alone_in_a_row(self) -> None:
        """They count no lines, even if 595 follows 594 by chance."""

        pages = ("594", "595", "612", "40", "633", "71")
        works = [f"R. {name}, Kite Lett., 2018, 75, ¶{page}"
                 for name, page in zip(NAMES, pages)]
        text = "\n".join(("References", *(
            f"{number}. {work}".replace(" ¶", "\n")
            for number, work in enumerate(works, start=1))))
        self.assertEqual(reference_entries((pdf_page(text),), LAYOUT),
                         [work.replace("¶", "") for work in works])

    def test_dois_broken_over_lines(self) -> None:
        # A DOI broken over lines is joined without a space, and a line
        # ending in a DOI ("10.1101/447995") is not a "12 / 25" footer.
        text = (
            "References\n"
            "Bates AS, Costa M. 2020. The Natverse. eLife 9:e53350. DOI:\n"
            "https://doi.org/10.\n"
            "7554/eLife.53350, PMID: 32286229\n"
            "Jin M, Weber SJ. 2019. SMART. bioRxiv. DOI: https://doi.org/\n"
            "10.1101/727529\n"
            "Kunst M, Baier H. 2019. An atlas. Neuron 103:21–38. DOI:\n"
            "https://doi.org/10.1016/j.neuron.\n"
            "2019.04.034, PMID: 31147152\n"
            "Lind R, Moe M. 2018. Kites and sand. Wind 3:4–5. DOI:\n"
            "https://doi.\n"
            "org/10.1000/\n"
            "kites.5, PMID: 31147153\n"
            "Shamash P, Steinmetz N. 2018. A tool for electrode tracks.\n"
            "bioRxiv. DOI: https://doi.org/10.1101/447995\n"
            "12 / 25\n"
        )
        entries = reference_entries((chunk("a", text),), LAYOUT)
        self.assertEqual(len(entries), 5)
        for entry, doi in zip(entries, (
            "https://doi.org/10.7554/eLife.53350,",
            "https://doi.org/10.1101/727529",
            "https://doi.org/10.1016/j.neuron.2019.04.034,",
            "https://doi.org/10.1000/kites.5,",
            "https://doi.org/10.1101/447995",
        )):
            with self.subTest(doi=doi):
                self.assertIn(doi, entry)
        self.assertNotIn("12 / 25", entries[-1])

    def test_explicit_short_references_use_opt_in_filter(self) -> None:
        text = (
            "References\n"
            "1. Nature 2020;12:22.\n"
            "2. Garcia L. A full reference about tissue dynamics. "
            "Science 2021;13:33.\n"
        )
        passages = (pdf_page(text),)
        standard = numbered_reference_entries(passages, LAYOUT)
        self.assertEqual([entry.number for entry in standard], [2])
        seen = []

        def accept_short(entry: str) -> bool:
            seen.append(entry)
            return entry.startswith("Nature 2020;")

        extended = reference_lists(
            passages, LAYOUT, accept_short=accept_short
        )[0].entries
        self.assertEqual(
            [entry.number for entry in extended], [1, 2]
        )
        self.assertTrue(extended[0].printed)
        self.assertEqual(seen, ["Nature 2020;12:22."])

    def test_short_references_of_a_numbered_list(self) -> None:
        """Where every number begins an entry, short ones are kept.

        """

        text = (
            "References\n"
            "1. Lee, B. A study of cells in culture. Nature 1, 2-3 (2019).\n"
            "2. arXiv:2001.01234\n"
            "3. J. Rossi, private communication.\n"
            "4. Ibid.\n"
            "5. Smith, J. A study of tissue. Nature 4, 5-6 (2020).\n"
        )
        passages = (pdf_page(text),)
        (found,) = reference_lists(
            passages, LAYOUT, accept_short=lambda entry: False)
        self.assertEqual([e.number for e in found.entries], [1, 2, 3, 5])
        # With fewer numbers, and for other tools, the limit holds.
        (found,) = reference_lists(
            (pdf_page(text[:text.index("4. Ibid.")]),), LAYOUT,
            accept_short=lambda entry: False)
        self.assertEqual([e.number for e in found.entries], [1])
        self.assertEqual(
            [e.number for e in numbered_reference_entries(passages, LAYOUT)],
            [1, 5])

    def test_lone_numbers_go_to_unnumbered_entries(self) -> None:
        # PLOS prints some numbers apart from their entries ("6.", "7."),
        # others inline ("8. Baggio"); a DOI broken after "2013." must not
        # start an entry that takes a number.
        text = (
            "References\n"
            "4. Meunier D, Tyler LK. Age-related reorganization. Neurobiol\n"
            "Aging 2014; 35: 42–54. https://doi.org/10.1016/j.neuro.2013.\n"
            "07.003 PMID: 23942392\n"
            "6.\n7.\n"
            "van den Heuvel MP, Pol HE. Exploring the brain network.\n"
            "Eur Neuropsychopharmacol 2010; 20: 519–534. PMID: 20471808\n"
            "Tijms BM, Wink AM. Connecting findings from graph studies.\n"
            "Neurobiol Aging 2013; 34: 2023–2036. PMID: 23541878\n"
            "8. Baggio HC, Junque C. Resting-state networks in Parkinson.\n"
            "CNS Neurosci Ther 2015; 21: 793–801. PMID: 26224057\n"
        )
        entries = numbered_reference_entries((chunk("a", text),), LAYOUT)
        self.assertEqual(
            [(e.number, e.text.split()[0], e.printed) for e in entries],
            [
                (4, "Meunier", True),
                (6, "van", True),
                (7, "Tijms", True),
                (8, "Baggio", True),
            ],
        )
        # The DOI broken over lines is joined without a space.
        self.assertIn("j.neuro.2013.07.003 PMID", entries[0].text)

    def test_lone_numbers_and_authors(self) -> None:
        # The numbers stand in a column of their own, one is lost, and the
        # entries have no end that tells them apart.
        text = (
            "References\n1.\n2.\n3.\n"
            "Abel RT, Brook M. Kites in the\n"
            "Sand Wind 2019, 3, on page 45\n"
            "Cole S, Dunn I. Tails in the\n"
            "Sand Wind 2020, 5, on page 67\n"
            "Ek L, Fox P. Silk and 2021 as the year of\n"
            "Vitamin D. Tails in the sand, 7, on page 89\n"
            "Gray E, Hill A. Lines in the\n"
            "Sand Wind 2022, 9, on page 10\n"
        )
        entries = numbered_reference_entries((chunk("a", text),), LAYOUT)
        self.assertEqual(
            [(e.number, e.printed, e.text[:4]) for e in entries],
            [(1, True, "Abel"), (2, True, "Cole"), (3, True, "Ek L"),
             (4, False, "Gray")],
        )

    def test_end_that_is_broken_over_two_lines(self) -> None:
        # Otherwise the second reference takes the third one with it, and its
        # number goes to the fourth.
        names = ("Abel", "Brook", "Cole", "Dunn", "Ek")
        text = "References\n" + "".join(
            f"{number}.\n{name} R. Kites of the north and their strings. J "
            f"Wind 201{number};{number}: {number}0–{number}9.\n"
            for number, name in enumerate(names, start=1)
        ).replace("2: 20–29.", "2:\n20–29.")
        self.assertEqual(
            [(entry.number, entry.text.split()[0]) for entry in
             numbered_reference_entries((chunk("a", text),), LAYOUT)],
            list(enumerate(names, start=1)))

    def test_numbers_inside_an_entry_start_no_entry(self) -> None:
        # A page range wrapped after its dash ("919–\n927.") looks like an
        # entry number but does not follow the previous one.
        text = (
            "References\n"
            "46. Smith J, Lee K. A study of brain networks. Brain 2011; 95:\n"
            "629–635. PMID: 21930184\n"
            "47. Weintraub D, Simuni T. Cognitive performance in early\n"
            "Parkinson disease. Mov Disord 2015; 30: 919–\n"
            "927. https://doi.org/10.1002/mds.26170 PMID: 25737166\n"
            "48. Winblad B, Amouyel P. Defeating Alzheimer disease in\n"
            "Europe. Lancet Neurol 2016; 15: 455–532.\n"
        )
        entries = numbered_reference_entries((chunk("a", text),), LAYOUT)
        self.assertEqual([e.number for e in entries], [46, 47, 48])
        self.assertIn("919– 927. https://doi.org", entries[1].text)

    def test_one_in_the_middle_of_a_reference(self) -> None:
        """It begins no second list."""

        names = ("Abel", "Brook", "Cole", "Dunn", "Ek", "Falk")
        for title in ("A (4, 6,\n1) design of strings", "Kites and sand –\n"
                      "1. A review of the north"):
            # Without a date, nothing but the heading tells the list.
            for heading, end in (
                ("References\n", "J. Wind 3, 10–19 (2019)."),
                ("References\n", "Sand Press."),
                ("", "J. Wind 3, 10–19 (2019)."),
            ):
                works = [f"{name}, R. {title} by {name}. {end}"
                         for name in names]
                text = f"Kites fly [1–6].\n{heading}" + "\n".join(
                    f"{number}. {work}"
                    for number, work in enumerate(works, start=1))
                with self.subTest(title=title, heading=heading, end=end):
                    (found,) = reference_lists(
                        (replace(chunk("a", text), kind="pdf_page"),), LAYOUT)
                    self.assertEqual([entry.text for entry in found.entries],
                                     [" ".join(work.split())
                                      for work in works])

    def test_headings_and_notes_behind_the_list(self) -> None:
        works = ["Abel, R. Kites of the north. J. Wind 1, 2–3 (2019).",
                 "Brook, M. The book of kites. J. Wind 4, 5–6 (2020)."]
        for heading in (
            "Acknowledgements", "ACKNOWLEDGMENTS", "Acknowledgment We thank",
            "A C K N O W L E D G M E N T S", "AC KNOWLED GME NTS",
            "Author Contributions", "Funding", "Funding The Sand Office",
            "FUNDING:", "Appendix A", "Conflict of Interest: none",
            "Conflict of Interest Statement: We have", "Competing interests",
            "Declaration of interests", "Online Methods", "STAR★METHODS",
            "KEY RESOURCES TABLE", "Supplementary information accompanies",
            "SUPPORTING INFORMATION", "Supporting information is on the web.",
            "S U P P O R T I N G I N F O R M AT I O N", "Publisher’s note The",
            "Publisher's  Note  The  beach  office", "Data availability",
            "Open Access This article is free.", "Supplementary Methods",
            "Supplemental results", "How to cite this article: Dunn I",
            "Address correspondence to:", "Pre-publication history",
            "Correspondence and requests for materials should go to Mia.",
            "Table 1. The kites of the office", "Fig. 2 | The beach",
        ):
            text = ("References\n" + "\n".join(works)
                    + f"\n{heading}\nAll kites are in the office.\n")
            with self.subTest(heading=heading):
                self.assertEqual(
                    reference_entries((chunk("a", text),), LAYOUT), works)

    def test_parts_of_a_draft_behind_the_list(self) -> None:
        """Tables and legends stand behind the references of a manuscript."""

        works = ["Abel, R. (2019). Kites of the north. J. Wind, 1, 2–3.",
                 "Brook, M. (2020). The book of kites. J. Wind, 4, 5–6."]
        for heading in ("Tables", "FIGURES", "Figure legends", "Legends",
                        "Tables and Figures", "List of figures:",
                        "Supplementary Materials", "Table captions"):
            for page, gap in ((pdf_page, "\n"),
                              (lambda text: chunk("a", text), "\n\n")):
                text = gap.join(("References", *works, heading,
                                 "The kites that the office has counted"))
                with self.subTest(heading=heading, gap=gap):
                    (found,) = reference_lists((page(text),), LAYOUT)
                    self.assertEqual(
                        [entry.text for entry in found.entries], works)
                    self.assertEqual(found.left_out, ())

    def test_words_of_a_heading_in_a_title(self) -> None:
        for title in ("funding of kites", "Funding of kites", "appendix of",
                      "Conflict of interest in the office of the beach",
                      "open access this article has", "Methods", "Open Access",
                      "supporting information of a kite",
                      "Supplementary information-based kites",
                      "Tables for the office", "tables", "Legends of kites",
                      "Figures Old and New", "Supplementary material is"):
            text = (f"Abel, R. All kites of the north, and their\n{title}\n"
                    "J. Wind 1, 2–3 (2019).\n")
            with self.subTest(title=title):
                self.assertEqual(
                    reference_entries(
                        (chunk("a", f"References\n{text}"),), LAYOUT),
                    [" ".join(text.split())])

    def test_captions_and_restarted_numbers_end_the_list(self) -> None:
        entries = "".join(
            f"{n}. Author{n} A. A study number {n} of cells. "
            f"Nature {n}, 2-3 (2019).\n"
            for n in range(1, 7)
        )
        cases = (
            "Table 1. Characteristics of the 40 participants.\n"
            "1. Age, years 65 ± 3 and more values per group\n",
            "Fig. 2 | The network of brain regions over the cortex.\n",
            "Supplementary Figure S3: Additional results for all.\n",
            "1. Patients were recruited at three clinical sites, all.\n",
        )
        for tail in cases:
            with self.subTest(tail=tail.split()[0]):
                found = numbered_reference_entries(
                    (chunk("a", f"References\n{entries}{tail}"),), LAYOUT
                )
                self.assertEqual(
                    [e.number for e in found], list(range(1, 7))
                )
                self.assertTrue(found[-1].text.endswith("(2019)."))

    def test_several_lists_are_found_and_chosen(self) -> None:
        main = "".join(
            f"{n}. Main{n} A. A main study {n} of cells. Nature {n}, 2 "
            f"(2019).\n" for n in range(1, 7)
        )
        extra = "".join(
            f"{n}. Extra{n} B. A supplementary study {n}. Cell {n}, 3 "
            f"(2020).\n" for n in range(1, 6)
        )
        text = (
            "Intro cites [1] and [6].\nReferences\n" + main
            + "Supplementary Information\nThe supplement cites [5].\n"
            "Supplementary References\n" + extra
        )
        passages = (chunk("a", text),)
        lists = reference_lists(passages, LAYOUT)
        self.assertEqual(
            [(found.index, found.heading, len(found.entries))
             for found in lists],
            [(0, "References", 6), (1, "Supplementary References", 5)],
        )
        self.assertIsInstance(lists[0], ReferenceList)
        self.assertEqual(
            lists[1].label, "Supplementary References (5 entries, 1–5)"
        )
        self.assertTrue(lists[0].entries[0].text.startswith("Main1"))
        self.assertTrue(
            numbered_reference_entries(passages, LAYOUT)[0]
            .text.startswith("Extra1")
        )
        # Each list's citing text: the main text, or the supplement.
        self.assertEqual(
            lists[0].body[0].text.strip(),
            "Intro cites [1] and [6].",
        )
        supplement = " ".join(passage.text for passage in lists[1].body)
        self.assertIn("The supplement cites [5].", supplement)
        self.assertNotIn("Main1", supplement)
        self.assertNotIn("Intro", supplement)

    def test_supplementary_methods_ends_main_reference_list(self) -> None:
        """A supplementary section is neither an entry nor lost body."""

        main = "".join(
            f"{n}. Main{n} A. A study of cells {n}. Nature {n}, 3 "
            f"(2019).\n" for n in range(1, 7)
        )
        text = (
            "Main work cites [1].\nReferences\n" + main
            + "Supplementary Methods\nAdditional experiments cite [1].\n"
            "Supplementary References\n"
            "1. Extra B. A supplementary study of cells. Cell 1, 3 "
            "(2020).\n"
        )
        passages = (chunk("a", text),)
        lists = reference_lists(passages, LAYOUT)
        self.assertEqual([len(ref.entries) for ref in lists], [6, 1])
        self.assertTrue(all(
            "Supplementary" not in entry.text
            for entry in lists[0].entries
        ))
        supplement = " ".join(part.text for part in lists[1].body)
        self.assertIn("Additional experiments cite [1].", supplement)
        self.assertNotIn("Main1", supplement)

    def test_unprinted_numbers_follow_the_previous(self) -> None:
        entries = numbered_reference_entries(
            (chunk("a", TWO_COLUMN.replace("1.\n2.\n", "")),), LAYOUT
        )
        self.assertEqual(
            [(e.number, e.printed) for e in entries],
            [(1, False), (2, False), (3, False)],
        )

    def test_overlapping_passages_are_read_once(self) -> None:
        # Lines 5-6 ("1. Smith", "2. Lee") are in both passages.
        lines = NUMBERED.splitlines()
        passages = (
            chunk("a", "\n".join(lines[:6])),
            chunk("b", "\n".join(lines[4:]), line=5),
        )
        self.assertEqual(passages[0].end_line, 6)
        self.assertEqual(joined_text(passages), "\n".join(lines))
        self.assertEqual(len(reference_entries(passages, LAYOUT)), 5)

    def test_differing_overlap_is_kept(self) -> None:
        passages = (
            chunk("a", "one\ntwo"),
            chunk("b", "TWO\nthree", line=2),
        )
        self.assertEqual(joined_text(passages), "one\ntwo\nTWO\nthree")

    def test_layout_is_immutable(self) -> None:
        with self.assertRaises(FrozenInstanceError):
            LAYOUT.entry_min_words = 1  # type: ignore[misc]


if __name__ == "__main__":
    unittest.main()
