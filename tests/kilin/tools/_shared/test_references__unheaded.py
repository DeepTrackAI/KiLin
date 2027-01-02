"""Test finding a reference list that has no heading.

Check lists by their printed numbers and what stands in them, and texts
that look like a list and are none: protocols, sections, milestones.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from dataclasses import replace
from itertools import product
from pathlib import Path
import re
from unittest import mock
import unittest

import kilin
from kilin.tools._shared.references import (
    joined_text,
    numbered_reference_entries,
    reference_entries,
    reference_lists,
)
from tests.kilin.tools._shared._references_support import (
    LAYOUT,
    PAPER_FIXTURES,
    WORKS,
    pdf_page,
)
from tests.kilin.tools._shared._support import chunk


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
        entries = numbered_reference_entries(passages, LAYOUT)
        self.assertEqual([entry.number for entry in entries],
                         [1, 2, 3, 4, 5, 6])
        self.assertTrue(entries[0].text.startswith("D. J. Evans"))
        found = reference_lists(passages, LAYOUT)
        self.assertEqual([item.label for item in found],
                         ["References (no heading) (6 entries, 1–6)"])
        # In-text citations are read from the text before the list.
        body = joined_text(found[0].body)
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
                page = UNTITLED_BODY.rstrip() + "\f" + text
                self.assertEqual(numbered_reference_entries(
                    [chunk("page", page)], LAYOUT,
                ), expected)

    def test_numbers_of_other_journals(self) -> None:
        # Endnotes of Word have raised numbers in a PDF, without a space.
        expected = [
            replace(entry, text=entry.text) for entry in
            numbered_reference_entries(
                [chunk("base", UNTITLED_BODY + UNTITLED_ENTRIES)], LAYOUT)]
        body = ("1 Kites\n\n2 Strings\n\nWe fly kites for 5 hours, with a "
                "string of\n3 metres. Kites1,2 are old.\n\n")
        for form in ("{}", "{} ", "({}) ", "({})"):
            for end in ("", "\n", "\n\nAcknowledgements\nWe thank all.\n"):
                text = re.sub(
                    r"(?m)^\[(\d)\] ", lambda match, form=form:
                    form.format(match[1]), UNTITLED_ENTRIES).rstrip()
                # The number of a page stands between two references.
                text = text.replace("(1994).\n", "(1994).\n\n7\n")
                passages = [chunk("a", f"{body}{text}{end}")]
                with self.subTest(form=form, end=end):
                    (found,) = reference_lists(passages, LAYOUT)
                    self.assertEqual(list(found.entries), expected)
                    self.assertEqual(
                        found.label,
                        "References (no heading) (6 entries, 1–6)")
                    self.assertIn("Kites1,2 are old.",
                                  joined_text(found.body))
                    self.assertNotIn("Gallavotti", joined_text(found.body))

    def test_other_numbers_that_are_no_list(self) -> None:
        places = "\n".join(
            f"{number}{place}, 21{number} 00 Lindby" for number, place in
            enumerate(("Kite Office", "Wind Institute", "Society of J. Abel",
                       "String Museum", "Sand Library"), start=1))
        entries = re.sub(r"(?m)^\[(\d)\] ", r"\1", UNTITLED_ENTRIES)
        for text in (
            places,
            # Four are too few.
            entries[:entries.index("5G. ")],
        ):
            with self.subTest(text=text[:20]):
                self.assertEqual(
                    reference_lists([chunk("a", text + "\n")], LAYOUT), [])

    def test_usual_lists_count_more_than_other_numbers(self) -> None:
        other = re.sub(r"(?m)^\[(\d)\] ", r"(\1) ", UNTITLED_ENTRIES)
        usual = re.sub(r"(?m)^\[(\d)\] ", r"\1. ", UNTITLED_ENTRIES)
        headed = ("References\n\n1. R. Abel, Kites, Wind 3, 1 (2019).\n"
                  "2. M. Brook, Strings, Wind 4, 2 (2020).\n")
        for text, label in (
            (usual, "References (no heading) (6 entries, 1–6)"),
            (headed, "References (2 entries, 1–2)"),
        ):
            for both in (f"{other}\nWe fly.\n\n{text}",
                         f"{text}\nWe fly.\n\n{other}"):
                with self.subTest(both=both[:30]):
                    (found,) = reference_lists([chunk("a", both)], LAYOUT)
                    self.assertEqual(found.label, label)

    def test_ends_of_entries_in_other_journals(self) -> None:
        """A book, and a page behind the year, end an entry as well.

        """

        text = (
            "We thank our colleagues.\n\n"
            "1) A. Smith: Phys. Rev. Lett. 24 (1970) 156.\n"
            "2) B. Lee and C. Wu: Rev. Sci. Instrum. 75\n\n"
            "(2004) 594.\n\n"
            "3) D. Ode, E. Gray, and F. Brown: Nat. Phys. 7 (2011)\n\n"
            "527.\n\n"
            "4) G. Black: Optics of Cells (Springer, Berlin,\n\n"
            "1989).\n\n"
            "5) H. White and I. Green: Cell 7, 8 (2012). PMID: 1772\n\n"
            "8438\n\n1\n"
        )
        (found,) = reference_lists((chunk("a", text),), LAYOUT)
        self.assertEqual([e.text for e in found.entries], [
            "A. Smith: Phys. Rev. Lett. 24 (1970) 156.",
            "B. Lee and C. Wu: Rev. Sci. Instrum. 75 (2004) 594.",
            "D. Ode, E. Gray, and F. Brown: Nat. Phys. 7 (2011) 527.",
            "G. Black: Optics of Cells (Springer, Berlin, 1989).",
            "H. White and I. Green: Cell 7, 8 (2012). PMID: 17728438",
        ])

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
                self.assertEqual(reference_lists(passages, LAYOUT), [])
                self.assertEqual(numbered_reference_entries(
                    passages, LAYOUT,
                ), [])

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

    def test_unheaded_compact_locator_only_entries(self) -> None:
        """Keep standalone DOI/arXiv references as strong evidence."""

        entries = [
            f"{n}) DOI: 10.1000/example{n}" for n in range(1, 4)
        ] + ["4) arXiv:2001.12345.", "5) PMID: 12345678.",
             "6) https://doi.org/10.1000/example6"]
        passages = [chunk("a", "\n".join(entries))]
        found = reference_lists(
            passages, LAYOUT, accept_short=lambda text: True,
        )[0].entries
        self.assertEqual([e.number for e in found], list(range(1, 7)))
        self.assertTrue(all(e.printed for e in found))

    def test_addresses_and_organizations(self) -> None:
        """Software and data have no authors, or not those of a person."""

        addresses = [f"https://kites.example/{page}" for page in (
            "rules", "sand", "data/2019.zip", "silk")]
        groups = ["Kite Collaboration, Silk, J. Wind 8 (2014) 17.",
                  "Kite Collaboration, arXiv:1901.01234.",
                  "Office of Wind, Sand, J. Wind 9 (2015) 18.",
                  "Office of Wind, https://doi.org/10.1000/sand"]
        for others, paged in product((addresses, groups), (
                pdf_page, lambda text: chunk("a", text))):
            works = [*WORKS[:2], *others, *WORKS[2:4]]
            text = "Kites fly.\n" + "\n".join(
                f"[{number}] {work}" for number, work in enumerate(
                    works, start=1))
            with self.subTest(others=others, paged=paged):
                (found,) = reference_lists(
                    (paged(text),), LAYOUT, accept_short=lambda text: True)
                self.assertEqual(
                    [entry.text for entry in found.entries], works)
        # A text about them is no list.
        text = "Kites fly.\n" + "\n".join(
            f"[{number}] The kite office counts all kites at {address}, and"
            "\nputs them there" for number, address in enumerate(
                addresses[:1] * 6, start=1))
        self.assertEqual(reference_lists((pdf_page(text),), LAYOUT), [])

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
        (found,) = reference_lists(passages, LAYOUT)
        body = found.body
        self.assertEqual([passage.identifier for passage in body], ["a"])
        self.assertNotIn("Evans", body[0].text)

    def test_heading_still_wins(self) -> None:
        # A paper with a heading is read from its heading.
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
        later = joined_text(found[1].body)
        self.assertIn("Supplemental text cites", later)
        self.assertNotIn("Note added", later)

    def test_date_below_the_authors_ends_no_entry(self) -> None:
        text = "We thank our colleagues.\n\n" + "".join(
            f"{n}. {name}, R. T. (201{n}).\nKites on beach {n}. J. Wind "
            f"{n}, 4{n}. https://doi.org/10.1000/wind.{n}\n"
            for n, name in enumerate(
                ("Abel", "Brook", "Cole", "Dunn", "Ek"), start=1)
        )
        (found,) = reference_lists((chunk("a", text),), LAYOUT)
        self.assertEqual([e.text[-6:] for e in found.entries],
                         [f"wind.{n}" for n in range(1, 6)])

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
                self.assertEqual(reference_lists(passages, LAYOUT), [])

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
        ) + "What we read\nLeCun, Y. (2015). Deep learning. Nature.\n"
        events = "".join(
            f"{n}. {2010 + n}: a milestone of the field is reached.\n"
            for n in range(1, 7)
        )
        persons = "".join(
            f"{n}. Ruth Abel: a kite over the beach ({2010 + n}).\n"
            for n in range(1, 7)
        )
        for text in (sections, events, persons):
            with self.subTest(text=text[:20]):
                passages = [chunk("a", text)]
                self.assertEqual(reference_lists(passages, LAYOUT), [])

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
                (found,) = reference_lists(passages, LAYOUT)
                self.assertEqual(len(found.entries), 6)
                self.assertEqual(found.body, (passages[0],))

    def test_two_lists_with_the_same_first_entry(self) -> None:
        supplement = UNTITLED_ENTRIES.replace("[2] D. J. Evans",
                                              "[2] F. Ritort")
        passages = [chunk("a", UNTITLED_BODY + UNTITLED_ENTRIES
                          + "\nSupplemental text cites [1].\n\n"
                          + supplement)]
        later = joined_text(reference_lists(passages, LAYOUT)[1].body)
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
        later = joined_text(reference_lists(passages, LAYOUT)[1].body)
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
        self.assertEqual(joined_text(found[0].body), UNTITLED_BODY)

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
        self.assertIn("120603-1", reference_entries([passage], LAYOUT)[0])


if __name__ == "__main__":
    unittest.main()
