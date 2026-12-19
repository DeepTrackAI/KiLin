"""Unit tests for the shared reference-list extractor.

Check that a paper's reference list is found by its heading and split into
the entries it prints, for numbered lists and for two-column layouts that
print the numbers apart from the entries, independently of any registered
tool's configuration.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from pathlib import Path
import unittest
from unittest import mock

import kilin

from kilin.tools._shared.references import (
    ReferenceList,
    ReferenceLayout,
    joined_text,
    numbered_reference_entries,
    pdf_text,
    reference_body,
    reference_entries,
    reference_list,
    reference_lists,
)
from tests.kilin.tools._shared._support import chunk

LAYOUT = ReferenceLayout(
    max_characters=40000,
    numbered_entries_min=5,
    running_line_repeats=3,
    running_line_words=12,
    entry_min_words=5,
)

PAPER_FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "pdfs"

NUMBERED = """Introduction
Some text cites earlier work [1].

References
1. Smith, J. A study of cells in culture. Nature 1, 2-3 (2019).
2. Lee, K. & Kim, H. Another study of tissue. Science 4, 5-6 (2020).
3. Wu, X. A third study about imaging methods. Cell 7, 8-9 (2021).
[4] Rossi, M. A fourth study about microscopy. PNAS 10, 11-12 (2022).
5) Garcia, L. A fifth study about dynamics. eLife 13, 14 (2023).
Acknowledgements We thank the facility.
6. Not a reference, this follows the list.
"""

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
        self.assertEqual(reference_list(passages, LAYOUT), "")
        self.assertEqual(reference_entries(passages, LAYOUT), [])

    def test_last_heading_wins_across_passages(self) -> None:
        passages = (
            chunk("a", "References\nCited in the intro.\n"),
            chunk("b", "## Bibliography\nThe real list.\n", line=3),
        )
        self.assertEqual(reference_list(passages, LAYOUT), "The real list.")

    def test_heading_variants(self) -> None:
        for heading in (
            "References",
            "REFERENCES:",
            "# Literature cited",
            "Works Cited",
            "Bibliography",
        ):
            with self.subTest(heading=heading):
                passages = (chunk("a", f"{heading}\nEntry text.\n"),)
                self.assertEqual(
                    reference_list(passages, LAYOUT), "Entry text."
                )

    def test_max_characters_cuts_the_list(self) -> None:
        passages = (chunk("a", "References\n" + "x" * 100),)
        layout = replace(LAYOUT, max_characters=10)
        # The limit counts from the end of the heading, its newline included.
        cut = reference_list(passages, layout)
        self.assertEqual(cut, "x" * 9)


class TestReferenceBody(unittest.TestCase):
    """Return the text before the reference list."""

    def test_cut_before_the_last_heading(self) -> None:
        passages = (
            chunk("a", "Introduction\nCells grow [1].\n"),
            chunk("b", "Results hold [2].\nReferences\n1. Smith\n", line=3),
            chunk("c", "2. Lee\n", line=6),
        )
        body = reference_body(passages)
        self.assertEqual(len(body), 2)
        self.assertEqual(body[1].text, "Results hold [2].\n")
        self.assertEqual((body[1].start_line, body[1].end_line), (3, 4))

    def test_heading_at_passage_start_drops_it(self) -> None:
        passages = (
            chunk("a", "Text [1].\n"),
            chunk("b", "References\n1. Smith\n", line=2),
        )
        self.assertEqual(reference_body(passages), passages[:1])

    def test_no_heading_keeps_everything(self) -> None:
        passages = (chunk("a", "Text only.\n"),)
        self.assertEqual(reference_body(passages), passages)


class TestReferenceEntries(unittest.TestCase):
    """Split the reference list into the entries it prints."""

    def test_numbered_list_splits_at_numbers_and_stops(self) -> None:
        entries = reference_entries((chunk("a", NUMBERED),), LAYOUT)
        self.assertEqual(len(entries), 5)
        self.assertTrue(entries[0].startswith("Smith, J. A study"))
        self.assertTrue(entries[3].startswith("Rossi, M."))
        self.assertTrue(entries[4].startswith("Garcia, L."))
        self.assertFalse(any("Not a reference" in e for e in entries))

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
            "12\n"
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
            "Shamash P, Steinmetz N. 2018. A tool for electrode tracks.\n"
            "bioRxiv. DOI: https://doi.org/10.1101/447995\n"
            "12 / 25\n"
        )
        entries = reference_entries((chunk("a", text),), LAYOUT)
        self.assertEqual(len(entries), 4)
        for entry, doi in zip(entries, (
            "https://doi.org/10.7554/eLife.53350,",
            "https://doi.org/10.1101/727529",
            "https://doi.org/10.1016/j.neuron.2019.04.034,",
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
        passages = (chunk("a", text),)
        standard = numbered_reference_entries(passages, LAYOUT)
        self.assertEqual([entry.number for entry in standard], [2])
        seen = []

        def accept_short(entry: str) -> bool:
            seen.append(entry)
            return entry.startswith("Nature 2020;")

        extended = numbered_reference_entries(
            passages, LAYOUT, accept_short=accept_short
        )
        self.assertEqual(
            [entry.number for entry in extended], [1, 2]
        )
        self.assertTrue(extended[0].printed)
        self.assertEqual(seen, ["Nature 2020;12:22."])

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
        first = numbered_reference_entries(passages, LAYOUT, which=0)
        self.assertTrue(first[0].text.startswith("Main1"))
        self.assertTrue(
            numbered_reference_entries(passages, LAYOUT)[0]
            .text.startswith("Extra1")
        )
        # Each list's citing text: the main text, or the supplement.
        self.assertEqual(
            reference_body(passages, 0)[0].text.strip(),
            "Intro cites [1] and [6].",
        )
        supplement = " ".join(
            passage.text for passage in reference_body(passages, 1)
        )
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
        self.assertEqual(
            [len(ref.entries) for ref in reference_lists(passages, LAYOUT)],
            [6, 1],
        )
        self.assertTrue(all(
            "Supplementary" not in entry.text
            for entry in numbered_reference_entries(
                passages, LAYOUT, which=0
            )
        ))
        supplement = " ".join(
            part.text for part in reference_body(passages, 1)
        )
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


# A Physical Review Letters layout (PhysRevLett.124.120603): the list
# follows the acknowledgments and "Note added" with no heading, and a body
# line starts with a citation.
UNTITLED_ENTRIES = """[1] D. J. Evans, E. G. D. Cohen, and G. P. Morriss,
Probability of Second Law Violations in Shearing Steady States, Phys.
Rev. Lett. 71, 2401 (1993).

[2] D. J. Evans and D. J. Searles, Equilibrium microstates which
generate second law violating steady states, Phys. Rev. E 50,
1645 (1994).

[3] D. J. Searles and D. J. Evans, Ensemble dependence of the
transient fluctuation theorem, J. Chem. Phys. 113, 3503
(2000).

[4] D. J. Searles and D. J. Evans, Fluctuation theorem for heat
flow, Int. J. Thermophys. 22, 123 (2001).

[5] G. Gallavotti and E. G. D. Cohen, Dynamical Ensembles in
Nonequilibrium Statistical Mechanics, Phys. Rev. Lett. 74,
2694 (1995).

[6] J. Kurchan, Fluctuation theorem for stochastic dynamics, J.
Phys. A 31, 3719 (1998).
"""
UNTITLED_BODY = """The scheme is built upon the finite time thermodynamic
uncertainty relation
[35,38] and its saturation in the very short time limit [1,2].

D. G. acknowledges the support from University of Padova.

Note added.—Recently, Refs. [5,6] have independently found further
proofs of the short-time inference scheme.

"""


class TestUntitledReferenceList(unittest.TestCase):
    """Find a list printed without a heading, and nothing else."""

    def test_list_without_a_heading_is_found(self) -> None:
        passages = [chunk("a", UNTITLED_BODY + UNTITLED_ENTRIES)]
        self.assertTrue(
            reference_list(passages, LAYOUT).startswith("[1] D. J. Evans")
        )
        entries = numbered_reference_entries(passages, LAYOUT)
        self.assertEqual([entry.number for entry in entries],
                         [1, 2, 3, 4, 5, 6])
        self.assertTrue(entries[0].text.startswith("D. J. Evans"))
        self.assertEqual(
            [found.label for found in reference_lists(passages, LAYOUT)],
            ["References (no heading) (6 entries, 1–6)"],
        )
        # In-text citations are read from the text before the list.
        body = joined_text(reference_body(passages))
        self.assertIn("Note added", body)
        self.assertNotIn("Gallavotti", body)

    def test_parenthesis_numbering_inline_and_detached(self) -> None:
        """Detect and split all numbering formats with the same bounds."""

        expected = numbered_reference_entries(
            [chunk("base", UNTITLED_BODY + UNTITLED_ENTRIES)], LAYOUT,
        )
        for detached in (False, True):
            with self.subTest(detached=detached):
                text = UNTITLED_ENTRIES
                for n in range(1, 7):
                    separator = "\n" if detached else " "
                    text = text.replace(f"[{n}] ", f"{n}){separator}")
                first, rest = text.split("\n4)", 1)
                passages = [chunk("a", UNTITLED_BODY),
                            chunk("b", first + "\n", line=20),
                            chunk("c", "4)" + rest, line=40)]
                found = reference_lists(passages, LAYOUT)
                self.assertEqual(len(found), 1)
                self.assertEqual(list(found[0].entries), expected)
                self.assertEqual(found[0].body, (passages[0],))
                self.assertEqual(reference_body(passages), found[0].body)
                self.assertTrue(reference_list(
                    passages, LAYOUT,
                ).startswith("1)"))
                page = UNTITLED_BODY.rstrip() + "\f" + text
                self.assertEqual(numbered_reference_entries(
                    [chunk("page", page)], LAYOUT,
                ), expected)

    def test_protocol_from_issue_is_not_a_bibliography(self) -> None:
        """Keep the numbered experimental protocol in the citing body."""

        protocol = (
            "Experimental protocol\n\n"
            "1. Prepare the apparatus using the configuration established\n"
            "during the preliminary experiments (2019).\n\n"
            "2. Calibrate the detector according to the procedure "
            "introduced\n"
            "during the second development phase (2020).\n\n"
            "3. Record the baseline signal using the acquisition "
            "settings\n"
            "established during instrument validation (2021).\n\n"
            "4. Perform the measurements using the updated experimental\n"
            "procedure (2022).\n\n"
            "5. Process the recorded trajectories according to the revised\n"
            "analysis workflow (2023).\n\n"
            "6. Compare the results with the measurements obtained during\n"
            "the final validation campaign (2024).\n"
        )
        for text in (protocol, protocol.replace(". ", ") ")):
            with self.subTest(text=text[:40]):
                passages = [chunk("a", text)]
                self.assertEqual(reference_list(passages, LAYOUT), "")
                self.assertEqual(reference_lists(passages, LAYOUT), [])
                self.assertEqual(numbered_reference_entries(
                    passages, LAYOUT,
                ), [])
                self.assertEqual(reference_body(passages), tuple(passages))

    def test_identifiers_in_instructions_are_not_bibliographies(self):
        """Require more than identifiers embedded in numbered prose."""

        for identifier in ("https://doi.org/10.1000/example",
                           "arXiv:2001.12345", "PMID: 12345678"):
            with self.subTest(identifier=identifier):
                for marker in (".", ")"):
                    protocol = "".join(
                        f"{n}{marker} Follow the calibration procedure "
                        f"described in {identifier}.\n"
                        for n in range(1, 7)
                    )
                    passages = [chunk("a", protocol)]
                    self.assertEqual(reference_lists(passages, LAYOUT), [])
                    self.assertEqual(reference_body(passages),
                                     tuple(passages))

    def test_unheaded_compact_locator_only_entries(self) -> None:
        """Keep standalone DOI/arXiv references as strong evidence."""

        entries = [
            f"{n}) DOI: 10.1000/example{n}" for n in range(1, 4)
        ] + ["4) arXiv:2001.12345.", "5) PMID: 12345678.",
             "6) https://doi.org/10.1000/example6"]
        passages = [chunk("a", "\n".join(entries))]
        found = numbered_reference_entries(
            passages, LAYOUT, accept_short=lambda text: True,
        )
        self.assertEqual([e.number for e in found], list(range(1, 7)))
        self.assertTrue(all(e.printed for e in found))

    def test_note_and_supplement_are_bounded_by_printed_numbers(self):
        """Preserve compact weak items, but reject intervening prose."""

        text = UNTITLED_ENTRIES.replace(
            "[3] D. J. Searles and D. J. Evans, Ensemble dependence of the\n"
            "transient fluctuation theorem, J. Chem. Phys. 113, 3503\n"
            "(2000).",
            "[3] See Supplemental Material at\n"
            "https://example.org/supplement/10.1000/test for details\n"
            "of the experimental procedure.",
        ).replace(
            "[4] D. J. Searles and D. J. Evans, Fluctuation theorem for heat\n"
            "flow, Int. J. Thermophys. 22, 123 (2001).",
            "[4] The normalization is arbitrary. We use this\n"
            "convention throughout the analysis.",
        )
        found = numbered_reference_entries([chunk("a", text)], LAYOUT)
        self.assertEqual([e.number for e in found], list(range(1, 7)))
        self.assertIn("for details of the experimental procedure.",
                      found[2].text)
        self.assertTrue(found[3].text.endswith(
            "convention throughout the analysis."
        ))
        self.assertTrue(all(e.printed for e in found))
        ambiguous = text.replace(
            "convention throughout the analysis.",
            "convention throughout the analysis.\n\nUnrelated new prose.",
        )
        self.assertEqual(reference_lists(
            [chunk("a", ambiguous)], LAYOUT,
        ), [])

    def test_detached_numbers_preserve_notes_and_preprints(self):
        """Keep the same entries when their printed numbers detach."""

        text = UNTITLED_ENTRIES.replace(
            "[3] D. J. Searles and D. J. Evans, Ensemble dependence of the\n"
            "transient fluctuation theorem, J. Chem. Phys. 113, 3503\n"
            "(2000).",
            "[3] The normalization is arbitrary throughout this analysis.",
        ).replace(
            "[5] G. Gallavotti and E. G. D. Cohen, Dynamical Ensembles in\n"
            "Nonequilibrium Statistical Mechanics, Phys. Rev. Lett. 74,\n"
            "2694 (1995).",
            "[5] A. Example, An estimation method, arXiv:2001.12345.",
        )
        expected = numbered_reference_entries([chunk("a", text)], LAYOUT)
        self.assertEqual(len(expected), 6)
        for marker in ("[{n}]", "{n}.", "{n})"):
            with self.subTest(marker=marker):
                detached = text
                for n in range(1, 7):
                    detached = detached.replace(
                        f"[{n}] ", marker.format(n=n) + "\n",
                    )
                self.assertEqual(numbered_reference_entries(
                    [chunk("a", detached)], LAYOUT,
                ), expected)

    def test_numbered_first_line_not_removed_as_running_head(self):
        """An inline marker distinguishes its text from running lines."""

        first = UNTITLED_ENTRIES.splitlines()[0][4:]
        body = (first + "\n") * 3 + UNTITLED_BODY
        expected = numbered_reference_entries(
            [chunk("a", UNTITLED_BODY + UNTITLED_ENTRIES)], LAYOUT,
        )
        self.assertEqual(numbered_reference_entries(
            [chunk("a", body + UNTITLED_ENTRIES)], LAYOUT,
        ), expected)

    def test_list_split_across_passages(self) -> None:
        entries = UNTITLED_ENTRIES.split("[4]")
        passages = [chunk("a", UNTITLED_BODY + entries[0]),
                    chunk("b", "[4]" + entries[1], line=40)]
        self.assertEqual(
            len(numbered_reference_entries(passages, LAYOUT)), 6
        )
        body = reference_body(passages)
        self.assertEqual([passage.identifier for passage in body], ["a"])
        self.assertNotIn("Evans", body[0].text)

    def test_heading_still_wins(self) -> None:
        # A paper with a heading is read from its heading, as before.
        text = (UNTITLED_BODY + "References\n"
                + UNTITLED_ENTRIES.replace("[6] J. Kurchan", "[6] J. Kurch"))
        found = reference_lists([chunk("a", text)], LAYOUT)
        self.assertEqual([item.label for item in found],
                         ["References (6 entries, 1–6)"])

    def test_two_untitled_lists_stay_apart(self) -> None:
        supplement = UNTITLED_ENTRIES.replace("Evans", "Ritort")
        passages = [chunk("a", UNTITLED_BODY + UNTITLED_ENTRIES
                          + "\nSupplemental text cites [1].\n\n"
                          + supplement)]
        found = reference_lists(passages, LAYOUT)
        self.assertEqual(
            [item.label for item in found],
            ["References (no heading, list 1) (6 entries, 1–6)",
             "References (no heading, list 2) (6 entries, 1–6)"],
        )
        self.assertNotIn("Ritort", " ".join(
            entry.text for entry in found[0].entries
        ))
        self.assertIn("Ritort", found[1].entries[0].text)
        # The second list's citing text starts after the first list.
        later = joined_text(reference_body(passages, which=1))
        self.assertIn("Supplemental text cites", later)
        self.assertNotIn("Note added", later)

    def test_numbered_text_that_is_not_a_list(self) -> None:
        for text in (
            # Numbered headings or steps, without years.
            "1. Introduction\n2. Methods\n3. Results\n4. Discussion\n"
            "5. Conclusions\n6. Outlook\n",
            # Too short to tell from numbered notes.
            UNTITLED_BODY + UNTITLED_ENTRIES.split("[5]")[0],
            # Citations that start lines, not a run from 1.
            "Text\n[35,38] and its saturation.\n[2] then\n[3] again\n",
        ):
            with self.subTest(text=text[:30]):
                passages = [chunk("a", text)]
                self.assertEqual(reference_list(passages, LAYOUT), "")
                self.assertEqual(reference_lists(passages, LAYOUT), [])
                self.assertEqual(len(reference_body(passages)), 1)

    def test_numbered_sections_and_events_with_years(self) -> None:
        # Sections citing by author and year, under a heading that is not
        # recognized, and dated events: numbered and dated, not references.
        section = (
            "{n}. {title}\nDeep learning changed imaging (LeCun et al., "
            "2015), after hand-made features (Smith and Lee, 2009), and now "
            "learns them (Wu et al., 2021). We extend this to live cells, "
            "with the setting and the data described in detail below.\n"
            "Further paragraphs follow without citations.\n\n"
        )
        sections = "".join(
            section.format(n=n, title=title)
            for n, title in enumerate(
                ("Introduction", "Related work", "Methods", "Results",
                 "Discussion", "Conclusions"), start=1,
            )
        ) + "Reference list\nLeCun, Y. (2015). Deep learning. Nature.\n"
        events = "".join(
            f"{n}. {2010 + n}: a milestone of the field is reached.\n"
            for n in range(1, 7)
        )
        for text in (sections, events):
            with self.subTest(text=text[:20]):
                passages = [chunk("a", text)]
                self.assertEqual(reference_lists(passages, LAYOUT), [])
                self.assertEqual(reference_body(passages), tuple(passages))

    def test_entries_printed_apart_from_their_numbers(self) -> None:
        # The list's first line is its number alone, which also starts a
        # body line ("[1] showed ...") or a numbered heading ("1. ...").
        for number, body in (
            ("[{n}]", "Text.\n[1] showed it [2,3], then [4-6] did.\n\n"),
            ("{n}.", "Text.\n1. Introduction\nCells [1], [2-6].\n\n"),
        ):
            with self.subTest(number=number):
                entries = "".join(
                    number.format(n=n) + f"\nA. Author{n}, Title {n}, Phys."
                    f" Rev. Lett. {70 + n}, {n}00 ({1990 + n}).\n"
                    for n in range(1, 7)
                )
                passages = [chunk("a", body), chunk("b", entries, line=9)]
                self.assertEqual(
                    len(numbered_reference_entries(passages, LAYOUT)), 6
                )
                self.assertEqual(reference_body(passages), (passages[0],))

    def test_two_lists_with_the_same_first_entry(self) -> None:
        supplement = UNTITLED_ENTRIES.replace("[2] D. J. Evans",
                                              "[2] F. Ritort")
        passages = [chunk("a", UNTITLED_BODY + UNTITLED_ENTRIES
                          + "\nSupplemental text cites [1].\n\n"
                          + supplement)]
        later = joined_text(reference_body(passages, which=1))
        self.assertIn("Supplemental text cites", later)
        self.assertNotIn("Note added", later)

    def test_later_list_in_overlapping_passages(self) -> None:
        # Indexed passages overlap by whole lines; the citing text of the
        # second list starts after the whole first list, not at a passage
        # boundary inside it.
        text = (UNTITLED_BODY + UNTITLED_ENTRIES
                + "\nSupplemental text cites [1].\n\n"
                + UNTITLED_ENTRIES.replace("Evans", "Ritort"))
        unit = kilin.SourceUnit(
            path=Path("paper.txt"), text=text, start_line=1,
            end_line=text.count("\n") + 1, kind="text",
        )
        passages = kilin.chunk_source_units(
            [unit], count_tokens=len, target_tokens=300, max_tokens=400,
            overlap_tokens=80,
        )
        self.assertGreater(len(passages), 3)
        later = joined_text(reference_body(passages, which=1))
        self.assertIn("Supplemental text cites", later)
        self.assertNotIn("Kurchan", later)

    def test_list_read_only_where_the_passages_show_it(self) -> None:
        # The PDF's column order shows a list that the passages, with the
        # numbers printed in a column of their own, do not: reading it
        # would leave the list in the citing text, where each number
        # would count as a citation.
        entries = [
            f"A. Author{n}, Title {n}, Phys. Rev. Lett. {70 + n}, {n}00 "
            f"({1990 + n})." for n in range(1, 7)
        ]
        indexed = (UNTITLED_BODY + "".join(f"[{n}]\n" for n in range(1, 7))
                   + "\n".join(entries) + "\n")
        column = UNTITLED_BODY + "".join(
            f"[{n}] {entry}\n" for n, entry in enumerate(entries, start=1)
        )
        passages = [chunk("a", indexed, path="paper.pdf")]
        with mock.patch(
            "kilin.tools._shared.references.pdf_text", return_value=column
        ):
            found = reference_lists(passages, LAYOUT, b"%PDF-1.7")
        self.assertEqual(found, [])
        self.assertEqual(reference_body(passages), tuple(passages))

    def test_list_at_the_top_of_a_pdf_page(self) -> None:
        # Pages of pdf_text are separated by a form feed alone.
        page = "Text.\n1. Introduction\nCells [1] and [2-6].\nThanks."
        column = page + "\f" + UNTITLED_ENTRIES
        passages = [chunk("a", page + "\n", path="paper.pdf"),
                    chunk("b", UNTITLED_ENTRIES, path="paper.pdf", line=5)]
        with mock.patch(
            "kilin.tools._shared.references.pdf_text", return_value=column
        ):
            entries = numbered_reference_entries(
                passages, LAYOUT, b"%PDF-1.7"
            )
        self.assertEqual([entry.number for entry in entries],
                         [1, 2, 3, 4, 5, 6])
        self.assertTrue(entries[0].text.startswith("D. J. Evans"))

    def test_many_numbered_runs_are_not_lists(self) -> None:
        run = UNTITLED_ENTRIES + "\nText between the runs.\n\n"
        passages = [chunk("a", UNTITLED_BODY + run * 4)]
        self.assertEqual(reference_lists(passages, LAYOUT), [])
        self.assertEqual(reference_body(passages), tuple(passages))

    def test_exact_bounds_exclude_inter_list_prose_and_captions(self) -> None:
        extra = UNTITLED_ENTRIES.replace("Evans", "Ritort")
        between = "Supplemental prose cites [1] and [2]."
        caption = "Fig. 2 | Additional data and body text."
        passages = [chunk(
            "a", UNTITLED_BODY + UNTITLED_ENTRIES
            + "\n" + between + "\n\n" + extra + "\n" + caption,
        )]
        lists = reference_lists(passages, LAYOUT)
        self.assertEqual(len(lists), 2)
        for found in lists:
            for entry in found.entries:
                self.assertNotIn(between, entry.text)
                self.assertNotIn(caption, entry.text)
            self.assertEqual(found.body, reference_body(passages, found.index))
        self.assertEqual(joined_text(lists[1].body).strip(), between)
        self.assertEqual(
            lists[0].entries[-1].text, lists[1].entries[-1].text,
        )

    def test_year_only_milestones_are_not_references(self) -> None:
        for prefix in ("Milestone reached", "Project A completed"):
            with self.subTest(prefix=prefix):
                text = "".join(
                    f"{n}. {prefix} ({2000+n}).\n" for n in range(1, 7)
                )
                passages = [chunk("a", text)]
                self.assertEqual(reference_lists(passages, LAYOUT), [])
                self.assertEqual(reference_body(passages), tuple(passages))

    def test_mixed_headed_and_unheaded_lists_in_both_orders(self) -> None:
        extra = UNTITLED_ENTRIES.replace("Evans", "Ritort")
        between = "The supplement cites [1]."
        for main_heading, extra_heading in (
            ("References\n", ""), ("", "Supplementary References\n"),
        ):
            with self.subTest(main_heading=main_heading):
                passages = [chunk(
                    "a", UNTITLED_BODY + main_heading + UNTITLED_ENTRIES
                    + "\n" + between + "\n\n" + extra_heading + extra,
                )]
                lists = reference_lists(passages, LAYOUT)
                self.assertEqual(len(lists), 2)
                self.assertEqual([len(x.entries) for x in lists], [6, 6])
                self.assertEqual(joined_text(lists[1].body).strip(), between)
                self.assertNotIn(between, lists[0].entries[-1].text)
                self.assertNotIn("Kurchan", joined_text(lists[1].body))

    def test_short_headed_main_and_unheaded_supplement(self) -> None:
        first = UNTITLED_ENTRIES.split("[3]")[0]
        extra = UNTITLED_ENTRIES.replace("Evans", "Ritort")
        passages = [chunk(
            "a", "Main cites [1].\nReferences\n" + first
            + "\nSupplement cites [2].\n\n" + extra,
        )]
        lists = reference_lists(passages, LAYOUT)
        self.assertEqual([len(x.entries) for x in lists], [2, 6])
        self.assertEqual(joined_text(lists[1].body).strip(),
                         "Supplement cites [2].")

    def test_last_entry_keeps_wrapped_ids_and_skipped_numbers(self) -> None:
        text = UNTITLED_ENTRIES.replace("[5]", "[6]").replace(
            "[6] J. Kurchan", "[8] J. Kurchan",
        )
        text += "https://doi.org/10.1000/article.\n1234\nPMID: 1772\n8438\n"
        passages = [chunk("a", UNTITLED_BODY + text
                          + "\nFollowing text cites [2].\n")]
        entries = numbered_reference_entries(passages, LAYOUT)
        self.assertEqual([e.number for e in entries], [1, 2, 3, 4, 6, 8])
        self.assertIn("article.1234", entries[-1].text)
        self.assertIn("PMID: 17728438", entries[-1].text)
        self.assertNotIn("Following text", entries[-1].text)

    def test_bare_doi_and_pmcid_remain_with_the_last_entry(self) -> None:
        text = (UNTITLED_BODY + UNTITLED_ENTRIES
                + "10.1000/standalone.doi\nPMCID: PMC123456\n"
                "Afterwards the supplement cites [1].\n")
        entries = numbered_reference_entries([chunk("a", text)], LAYOUT)
        self.assertEqual(len(entries), 6)
        self.assertIn("10.1000/standalone.doi", entries[-1].text)
        self.assertIn("PMCID: PMC123456", entries[-1].text)
        self.assertNotIn("Afterwards", entries[-1].text)

    def test_ambiguous_inter_entry_prose_does_not_make_a_list(self) -> None:
        passages = [chunk(
            "a", UNTITLED_BODY + UNTITLED_ENTRIES.replace(
                "[4]", "Another body paragraph cites [1].\n\n[4]",
            ),
        )]
        self.assertEqual(reference_lists(passages, LAYOUT), [])

    def test_short_earlier_run_is_not_later_citing_text(self) -> None:
        short = UNTITLED_ENTRIES.split("[4]")[0]
        passages = [chunk(
            "a", UNTITLED_BODY + short + "\nLater study cites [1].\n"
            "References\n" + UNTITLED_ENTRIES,
        )]
        lists = reference_lists(passages, LAYOUT)
        self.assertEqual(len(lists), 1)
        self.assertEqual(len(lists[0].entries), 6)
        self.assertEqual(lists[0].body, ())
        self.assertEqual(reference_body(passages), ())

    def test_empty_index_chunks_do_not_authorize_pdf_fallback(self) -> None:
        with mock.patch(
            "kilin.tools._shared.references.pdf_text",
            return_value="References\n" + UNTITLED_ENTRIES,
        ):
            self.assertEqual(reference_lists(
                [chunk("a", "", path="paper.pdf")], LAYOUT, b"%PDF-1.7",
            ), [])

    def test_file_only_heading_does_not_allow_unheaded_list(self) -> None:
        with mock.patch(
            "kilin.tools._shared.references.pdf_text",
            return_value=("References\n" + UNTITLED_ENTRIES
                          + "\nOther work cites [1].\n"
                          + UNTITLED_ENTRIES.replace("Evans", "Ritort")),
        ):
            found = reference_lists((), LAYOUT, b"%PDF-1.7")
        self.assertEqual(len(found), 1)
        self.assertIn("Evans", found[0].entries[0].text)
        self.assertEqual(found[0].body, ())

    def test_out_of_range_does_not_silently_select_another_list(self) -> None:
        passages = [chunk("a", UNTITLED_BODY + UNTITLED_ENTRIES)]
        self.assertEqual(reference_list(passages, LAYOUT, which=7), "")
        self.assertEqual(numbered_reference_entries(
            passages, LAYOUT, which=7), [])
        self.assertEqual(reference_body(passages, which=7), ())

    def test_same_count_different_extraction_keeps_indexed(self) -> None:
        indexed = UNTITLED_BODY + UNTITLED_ENTRIES
        preferred = indexed.replace("Evans", "Ritort")
        passages = [chunk("a", indexed, path="paper.pdf")]
        with mock.patch(
            "kilin.tools._shared.references.pdf_text", return_value=preferred
        ):
            found = reference_lists(passages, LAYOUT, b"%PDF-1.7")
        self.assertEqual(len(found), 1)
        self.assertIn("Evans", found[0].entries[0].text)
        self.assertNotIn("Ritort", found[0].entries[0].text)
        self.assertEqual(found[0].body, reference_body(passages))

    def test_cached_unindexed_lists_are_not_recovered(self) -> None:
        from kilin.sources._extraction import PdfPageExtraction

        source = kilin.SourceFile(
            Path("paper.pdf"),
            "Indexed body.\f" + UNTITLED_ENTRIES,
            (PdfPageExtraction(1, "native"), PdfPageExtraction(2, "ocr",
              engine_version="test", model_id="test", render_dpi=144.0)),
        )
        passages = [chunk("a", "Indexed body.", path="paper.pdf")]
        with mock.patch(
            "kilin.tools._shared.references.pdf_text", return_value=""
        ):
            self.assertEqual(reference_lists(
                passages, LAYOUT, b"%PDF-1.7", cached_pdf=source,
            ), [])

    def test_mixed_pdf_page_bounds_and_provenance(self) -> None:
        from kilin.sources._extraction import PdfPageExtraction
        from tests.kilin.tools._shared._pdf_support import pdf_chunk

        native = PdfPageExtraction(1, "native")
        ocr = PdfPageExtraction(2, "ocr", engine_version="test",
                                model_id="test", render_dpi=144.0)
        first, rest = UNTITLED_ENTRIES.split("[4]")
        page1 = "Main cites [1].\n" + first
        page2 = ("[4]" + rest + "\nThe supplement cites [2].\n"
                 + UNTITLED_ENTRIES.replace("Evans", "Ritort"))
        passages = [
            replace(pdf_chunk("first", page1, page=1), pdf_extraction=native),
            replace(pdf_chunk("next", page2, page=2), pdf_extraction=ocr),
        ]
        # The alternate text contains a different OCR list. It must not
        # replace text accepted into the index, even on the same page.
        cached = kilin.SourceFile(
            Path("paper.pdf"), page1 + "\f" + page2.replace("Ritort", "Other"),
            (native, ocr),
        )
        with mock.patch(
            "kilin.tools._shared.references.pdf_text",
            return_value=page1 + "\fDifferent native OCR substitute.",
        ):
            lists = reference_lists(
                passages, LAYOUT, b"%PDF-1.7", cached_pdf=cached,
            )
        self.assertEqual(len(lists), 2)
        self.assertEqual(lists[0].body[0].pdf_extraction, native)
        self.assertEqual(lists[1].body[0].pdf_extraction, ocr)
        self.assertEqual(lists[1].body[0].identifier, "next")
        self.assertIn("Ritort", lists[1].entries[0].text)
        self.assertEqual(joined_text(lists[1].body).strip(),
                         "The supplement cites [2].")
        self.assertEqual(
            lists[1].body[0].start_line + lists[1].body[0].text[
                :lists[1].body[0].text.index("The supplement")
            ].count("\n"),
            page2[:page2.index("The supplement")].count("\n") + 1,
        )


class TestCompleteUnheadedBibliography(unittest.TestCase):
    """Check a synthetic 59-entry bibliography with page provenance."""

    def test_complete_bibliography_and_page_furniture(self) -> None:
        from kilin.sources._extraction import PdfPageExtraction

        fixture = (PAPER_FIXTURES.parent / "references"
                   / "synthetic_59.txt")
        text = fixture.read_text(encoding="utf-8")
        source = kilin.SourceFile(
            Path("synthetic.pdf"), text, tuple(
                PdfPageExtraction(n, "native") for n in range(1, 7)
            ),
        )
        passages = kilin.chunk_source_units(
            kilin.extract_source_units([source]),
            count_tokens=lambda part: len(part.split()),
            target_tokens=100, max_tokens=125, overlap_tokens=20,
        )
        self.assertGreater(len(passages), 6)
        with mock.patch(
            "kilin.tools._shared.references.pdf_text", return_value=text,
        ):
            lists = reference_lists(
                passages, LAYOUT, b"%PDF-1.7", cached_pdf=source,
            )
        self.assertEqual(len(lists), 1)
        entries = lists[0].entries
        expected = {
            n: (f"A. Example{n}, Study of synthetic systems {n}, "
                f"Example Journal {n}, {1000+n} (2020).")
            for n in range(1, 60)
        }
        expected.update({
            12: "B. Example, A synthetic book on measurements "
                "(Example Press, 2018).",
            18: "C. Example, Measurements at equilibrium, Example "
                "Journal 18, 123–145 (2019).",
            26: "D. Example, Data identifier for a synthetic study, "
                "123456-7 Example Journal 26, 123456 (2020).",
            46: "See Supplemental Material at "
                "https://example.org/supplement/10.1000/example "
                "for details of the measurements.",
            49: "The normalization is arbitrary. We use this "
                "convention throughout the analysis.",
            58: "E. Example, A study of hypothetical currents, "
                "arXiv:2001.12345.",
            59: "F. Example, An estimation method for synthetic data, "
                "arXiv:2002.12345.",
        })
        self.assertEqual(
            [(e.number, e.text, e.printed) for e in entries],
            [(n, expected[n], True) for n in range(1, 60)],
        )
        self.assertEqual(
            numbered_reference_entries(passages, LAYOUT), list(entries),
        )
        self.assertEqual(lists[0].body, reference_body(passages))
        body = joined_text(lists[0].body)
        self.assertIn("Acknowledgments.", body)
        self.assertIn("Note added.", body)
        self.assertNotIn("A. Example1", body)
        self.assertNotIn("Subsequent discussion", body)
        self.assertTrue(all(c.pdf_extraction is not None
                            for c in lists[0].body))

    def test_unconfirmed_numeric_line_is_retained(self) -> None:
        """A lone page-like identifier can be genuine metadata."""

        from kilin.sources._extraction import PdfPageExtraction
        from tests.kilin.tools._shared._pdf_support import pdf_chunk

        text = ("References\n"
                "1. A. Example, An identifier printed on its own line.\n"
                "120603-1\n")
        passage = replace(pdf_chunk("first", text, page=1),
                          pdf_extraction=PdfPageExtraction(1, "native"))
        self.assertIn("120603-1", reference_list([passage], LAYOUT))
        self.assertIn("120603-1", reference_entries([passage], LAYOUT)[0])


class TestPdfText(unittest.TestCase):
    """Read PDF pages in column order."""

    def test_two_column_reference_list_in_order(self) -> None:
        file = PAPER_FIXTURES / "mijalkov25computational.pdf"
        text = pdf_text(file)
        self.assertIn("\f", text)
        # Extracted text interleaves references 1-4 and 23-28; read in
        # column order, the 96 printed numbers come out 1, 2, ..., 96.
        entries = numbered_reference_entries((), LAYOUT, file)
        self.assertEqual([e.number for e in entries], list(range(1, 97)))
        self.assertTrue(all(e.printed for e in entries))
        self.assertTrue(entries[26].text.startswith("LeCun, Y."))

    def test_column_order_matches_indexed_native_page_content(self) -> None:
        from kilin.sources._extraction import PdfPageExtraction
        from kilin.sources.extensions.sources_pdf import read_source_file

        file = PAPER_FIXTURES / "mijalkov25computational.pdf"
        source = read_source_file(file, Path(file.name))
        source = replace(source, pdf_pages=tuple(
            PdfPageExtraction(page, "native")
            for page in range(1, len(source.text.split("\f")) + 1)
        ))
        passages = kilin.chunk_source_units(
            kilin.extract_source_units([source]),
            count_tokens=lambda text: len(text.split()),
            target_tokens=250, max_tokens=350, overlap_tokens=40,
        )
        found = reference_lists(
            passages, LAYOUT, file, cached_pdf=source,
        )
        self.assertEqual(len(found), 1)
        self.assertEqual([e.number for e in found[0].entries],
                         list(range(1, 97)))
        self.assertTrue(found[0].entries[26].text.startswith("LeCun, Y."))
        self.assertTrue(all(c.pdf_extraction is not None
                            for c in found[0].body))
        self.assertNotIn("References\n", joined_text(found[0].body))

    def test_other_committed_pdf_reference_lists(self) -> None:
        papers = (
            ("mijalkov17braph.pdf", 56, "Sporns O."),
            ("tiunn26braph2.pdf", 25, "Seguin C"),
        )
        for name, count, first_author in papers:
            with self.subTest(name=name):
                entries = numbered_reference_entries(
                    (), LAYOUT, PAPER_FIXTURES / name
                )
                self.assertEqual(
                    [entry.number for entry in entries],
                    list(range(1, count + 1)),
                )
                self.assertTrue(all(entry.printed for entry in entries))
                self.assertTrue(entries[0].text.startswith(first_author))

    def test_other_files_use_the_passages(self) -> None:
        self.assertEqual(pdf_text(Path("notes.md")), "")
        self.assertEqual(pdf_text(Path("missing.pdf")), "")
        passages = (chunk("a", NUMBERED),)
        self.assertEqual(
            reference_list(passages, LAYOUT, Path("missing.pdf")),
            reference_list(passages, LAYOUT),
        )


if __name__ == "__main__":
    unittest.main()
