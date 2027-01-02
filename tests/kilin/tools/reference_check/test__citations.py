"""Unit tests for finding numbered in-text citations.

Check bracketed, written-out and superscript markers, font confirmation
of superscripts, rejection of author, affiliation and exponent markers,
and diagnostics for uncited and out-of-list numbers, independently of
the tool's configuration.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin.tools.reference_check._citations import (
    STYLE_AUTHOR_YEAR,
    STYLE_BRACKETS,
    STYLE_NONE,
    STYLE_PARENTHESES,
    STYLE_SUPERSCRIPT,
    STYLE_WRITTEN,
    CitationRules,
    cited_numbers,
    find_citations,
    labels_as_numbers,
    superscript_runs,
)
from tests.kilin.sources._pdf_support import Font, Page, make_pdf
from tests.kilin.tools._shared._support import chunk

RULES = CitationRules(
    bracket_markers_min=2,
    superscript_ratio=0.85,
    signature_characters=8,
    max_range=50,
    unit_words=frozenset({"cm", "log", "nm"}),
    byline_share=0.5,
)
PAPER_FIXTURES = Path(__file__).resolve().parents[3] / "fixtures" / "pdfs"


class TestCitedNumbers(unittest.TestCase):
    """Expand one marker into reference numbers."""

    def test_lists_and_ranges(self) -> None:
        self.assertEqual(cited_numbers("3", 50), (3,))
        self.assertEqual(cited_numbers("3,4", 50), (3, 4))
        self.assertEqual(cited_numbers("2, 5–7", 50), (2, 5, 6, 7))
        self.assertEqual(cited_numbers("1-3", 50), (1, 2, 3))

    def test_invalid_markers(self) -> None:
        for marker in ("0", "7–3", "1–90", "1–2–3"):
            with self.subTest(marker=marker):
                self.assertIsNone(cited_numbers(marker, 50))


class TestLabels(unittest.TestCase):
    """A label in brackets means the number of its reference."""

    def test_labels_in_brackets_become_numbers(self) -> None:
        labels = {"Abe19": 1, "BC16": 2, "DEF+18b": 3, "S1": 4, "S3": 6,
                  "Gra": 7}
        for text, expected in (
            ("Kites fly [Abe19].", "Kites fly [1]."),
            ("Kites fly [Abe19, BC16], and far.", "Kites fly [1, 2], and "
             "far."),
            ("Kites fly [BC16;\nDEF + 18b].", "Kites fly [2,\n3]."),
            ("By [Abe19, Theorem 3], kites fly.",
             "By [1, Theorem 3], kites fly."),
            ("Kites fly [S1–S3, Gra].", "Kites fly [4–6, 7]."),
            ("Neither Abe19 nor [Xyz99], [Abe190], [a; b] and [Kite].", None),
            ("Nor [2Abe19] and [Abe19_2].", None),
        ):
            with self.subTest(text=text):
                (changed,) = labels_as_numbers((chunk("a", text),), labels)
                self.assertEqual(
                    changed, chunk("a", text if expected is None
                                   else expected))


class TestBrackets(unittest.TestCase):
    """Bracketed markers need no confirmation."""

    def test_bracket_citations_and_diagnostics(self) -> None:
        passages = (
            chunk(
                "a",
                "Brains are networks [1]. Graphs measure them [2, 4–5].\n"
                "A later study disagrees [7].\n",
            ),
        )
        scan = find_citations(passages, 6, None, RULES)
        self.assertEqual(scan.style, STYLE_BRACKETS)
        self.assertEqual(
            [c.numbers for c in scan.citations], [(1,), (2, 4, 5), (7,)]
        )
        self.assertEqual(
            scan.citations[1].sentence.text, "Graphs measure them [2, 4–5]."
        )
        self.assertEqual(scan.uncited, (3, 6))
        self.assertEqual(scan.beyond_list, (7,))

    def test_place_in_the_cited_work(self) -> None:
        for shown, marker, numbers in (
            ("[3, Theorem 1.2]", "3", (3,)),
            ("[2, 3, Thm. A.1]", "2, 3", (2, 3)),
            ("[2–4, pp. 5–7]", "2–4", (2, 3, 4)),
            ("[3,\nSec. II B]", "3", (3,)),
            ("[3, §5]", "3", (3,)),
            ("[3, and references therein]", "3", (3,)),
            ("[1, log 5]", None, ()),
            ("[1, 5-a]", None, ()),
        ):
            with self.subTest(shown=shown):
                text = f"Kites fly for long {shown} in spring."
                scan = find_citations((chunk("a", text),), 5, None, RULES)
                self.assertEqual(
                    [(text[cited.start:cited.end], cited.marker, cited.numbers)
                     for cited in scan.citations],
                    [(shown, marker, numbers)] if marker else [])

    def test_few_brackets_without_superscripts(self) -> None:
        # Fewer than bracket_markers_min, but nothing else to look for.
        rules = CitationRules(
            bracket_markers_min=5,
            superscript_ratio=0.85,
            signature_characters=8,
            max_range=50,
            unit_words=frozenset({"cm"}),
            byline_share=0.5,
        )
        passages = (chunk("a", "Only one citation here [2].\n"),)
        scan = find_citations(passages, 3, None, rules)
        self.assertEqual(scan.style, STYLE_BRACKETS)
        self.assertEqual([c.numbers for c in scan.citations], [(2,)])
        # With superscripts in the PDF, one bracket is not enough.
        scan = find_citations(passages, 3, {"7": ("other",)}, rules)
        self.assertEqual(scan.style, STYLE_SUPERSCRIPT)

    def test_parenthesized_citations(self) -> None:
        passages = (
            chunk(
                "a",
                "Single molecules move in cells (1). Motion is anomalous "
                "(6,7), as shown (15,30–32). The MSD is 4Dt (2). See "
                "Equation (3) and Eqs. (4) and (5). The steps are: (1) "
                "detection, then linking. Earlier work (8), and later.\n",
            ),
        )
        scan = find_citations(passages, 40, None, RULES)
        self.assertEqual(scan.style, STYLE_PARENTHESES)
        self.assertEqual(
            [c.numbers for c in scan.citations],
            [(1,), (6, 7), (15, 30, 31, 32), (2,), (8,)],
        )

    def test_parentheses_lose_to_superscripts(self) -> None:
        # A superscript paper numbers its equations in parentheses.
        passages = (
            chunk(
                "a",
                "Diffusion is anomalous in cells12,13,14. It is described by "
                "Equation (1), by the model (2), and in the methods (3).\n",
            ),
        )
        scan = find_citations(passages, 40, {"121314": ("cells",)}, RULES)
        self.assertEqual(scan.style, STYLE_SUPERSCRIPT)
        self.assertEqual([c.numbers for c in scan.citations], [(12, 13, 14)])

    def test_written_references_without_other_citation_styles(self) -> None:
        passages = (
            chunk(
                "a",
                "Earlier work in Ref. 2 established this. Another method "
                "follows refs. 3,4 and refs 6–7. The grant was Ref. "
                "001-P-00038, not a citation.\n",
            ),
        )
        scan = find_citations(passages, 6, None, RULES)
        self.assertEqual(scan.style, STYLE_WRITTEN)
        self.assertEqual(
            [citation.numbers for citation in scan.citations],
            [(2,), (3, 4), (6, 7)],
        )
        self.assertEqual(scan.uncited, (1, 5))
        self.assertEqual(scan.beyond_list, (7,))
        self.assertEqual(
            [
                citation.sentence.text[citation.start : citation.end]
                for citation in scan.citations
            ],
            ["Ref. 2", "refs. 3,4", "refs 6–7"],
        )

    def test_written_references_with_unrelated_pdf_superscripts(self) -> None:
        passages = (
            chunk("a", "These results follow Ref. 2 and refs. 3,4.\n"),
        )
        scan = find_citations(passages, 5, {"99": ("unrelated",)}, RULES)
        self.assertEqual(scan.style, STYLE_WRITTEN)
        self.assertEqual(
            [citation.numbers for citation in scan.citations],
            [(2,), (3, 4)],
        )

    def test_no_style_without_brackets_or_pdf(self) -> None:
        passages = (chunk("a", "Cells grow in 3 groups of 12 samples.\n"),)
        scan = find_citations(passages, 3, None, RULES)
        self.assertEqual(scan.style, STYLE_NONE)
        self.assertEqual(scan.citations, ())
        self.assertEqual(scan.uncited, (1, 2, 3))


class TestTextBehindTheList(unittest.TestCase):

    def test_only_what_fits_a_reference_counts_behind_the_list(self) -> None:
        """There can be another list, such as the other papers of a series."""

        entries = ((1, "Abel, R., 2019. Kites."),
                   (2, "Brook, M., 2020. Silk."),
                   (3, "Cole, S., 2021. Sand."), (4, "Cole, S., 2021. Wind."))
        text, other = "Kites fly (Abel, 2019; Dunn, 2018).", (
            "Silk (Brook, 2020) and sand (Cole, 2021) in tests (Ek, 2017).\n"
            "Ek and Falk (2016) Strings. Gran et al. (2015) Tails.\n")
        scan = find_citations((chunk("a", text),), 4, None, RULES, entries,
                              (chunk("b", other),))
        self.assertEqual([c.numbers for c in scan.citations], [(1,), (2,)])
        self.assertEqual(scan.unresolved, ("Dunn, 2018",))
        self.assertEqual(scan.unsure, ())
        self.assertEqual(scan.ambiguous, (("Cole, 2021", (3, 4)),))
        self.assertEqual(scan.uncited, ())

    def test_citations_behind_the_list_in_the_same_style(self) -> None:
        entries = ((1, "Abel, R., 2019. Kites."),
                   (2, "Brook, M., 2020. Silk."),
                   (3, "Cole, S., 2021. Sand."))
        raised = {"2": ("ofbrook",), "3": ("ofcole", "ofwind")}
        # The text in front of the list tells the style of the paper. Behind
        # it, other numbers can stand in brackets or parentheses.
        for first, behind, superscripts, known, cited in (
            ("All kites [1] fly.", "We used silk [3]. Step (2) is next.",
             None, (), [(1,), (3,)]),
            ("All kites (1) fly.", "We used silk (3) and string [2].",
             None, (), [(1,), (3,)]),
            ("Kites are those of Brook2.",
             "We used the sand of Cole3. Rows [1], [2], [3], [4] and [5].",
             raised, (), [(2,), (3,)]),
            ("All kites (Abel, 2019) fly.",
             "We used sand (Cole, 2021) in tests [1], [2], [3].",
             None, entries, [(1,), (3,)]),
            # A list without numbers can be cited by the places of its works.
            ("All kites [1] fly.",
             "We used silk [3]. (Abel, 2019; Cole, 2021) (Brook, 2020)",
             None, entries, [(1,), (3,)]),
            ("As in Ref. 1, kites fly.", "We used sand as in Ref. 3.",
             {"9": ("nothing",)}, (), [(1,), (3,)]),
            ("As in Ref. 1, kites fly.", "We used sand as in Ref. 3.",
             None, (), [(1,), (3,)]),
        ):
            with self.subTest(behind=behind):
                scan = find_citations(
                    (chunk("a", first),), 3, superscripts, RULES, known,
                    (chunk("b", behind),))
                self.assertEqual(
                    [citation.numbers for citation in scan.citations], cited)
                self.assertEqual(
                    scan.uncited, tuple(
                        {1, 2, 3} - {number for numbers in cited
                                     for number in numbers}))


class TestAuthorYear(unittest.TestCase):
    """Author-year citations of an unnumbered reference list."""

    ENTRIES = (
        (1, "Brown, A. (2018). Networks. J 1, 2."),
        (2, "Lee, B. (2019). One. J 2, 3."),
        (3, "Lee, B. (2019). Two. J 3, 4."),
        (4, "Smith, J., Wu, C., & Ode, D. (2020). Graphs. J 4, 5."),
        (5, "Wu, C. (2020). Unused. J 5, 6."),
        (6, "Ode, D. (2021). One. J 6, 7."),
        (7, "Ode, D. (2021). Two. J 7, 8."),
    )

    def test_resolved_ambiguous_missing_and_uncited(self) -> None:
        passages = (chunk(
            "a",
            "Brains are networks (Brown 2018; Lee 2019b).\n"
            "Smith et al. (2020) measured them, as did others (Ode 2021).\n"
            "Graphs help (e.g., Smith et al., 2020, p. 4; Gray et al. "
            "2017; WHO-Ek 2016).\nPhases differ (Phase 2020).\n",
        ),)
        scan = find_citations(passages, 7, None, RULES, self.ENTRIES)
        self.assertEqual(scan.style, STYLE_AUTHOR_YEAR)
        self.assertEqual(
            [(c.marker, c.numbers) for c in scan.citations],
            [("(Brown 2018; Lee 2019b)", (1, 3)),
             ("Smith et al. (2020)", (4,)),
             ("(e.g., Smith et al., 2020, p. 4; Gray et al. 2017; WHO-Ek "
              "2016)", (4,))],
        )
        citation = scan.citations[1]
        self.assertTrue(citation.author_year)
        self.assertEqual(
            citation.sentence.text[citation.start:citation.end],
            "Smith et al. (2020)",
        )
        self.assertEqual(scan.ambiguous, (("Ode, 2021", (6, 7)),))
        # Next to a citation that is in the list, any name is sure enough.
        self.assertEqual(
            scan.unresolved, ("Gray et al., 2017", "WHO-Ek, 2016"))
        # Entry 2 is never cited; 6 and 7 may be, by the ambiguous one.
        self.assertEqual(scan.uncited, (2, 5))

    def test_words_in_front_of_the_authors(self) -> None:
        """What is cited, or its title, can stand there."""

        entries = (*self.ENTRIES,
                   (8, "Ek, T. & Falk, A. (2017). The flight of nets. J 8."))
        for text, numbers in (
            ("Nets grow (NETTOOL, Smith et al., 2020).", (4,)),
            ("Nets grow (e.g. Net Tool, Brown, 2018).", (1,)),
            ("Nets fly (The Flight of Nets, Ek and Falk, 2017).", (8,)),
            ("Nets fly (Falk and Ek 2017).", (8,)),
            ("Nets fly (FALK and EK, 2017).", (8,)),
            # Not without the first author, and not in another year.
            ("Nets grow (Wu and Ode, 2020).", ()),
            ("Nets grow (NETTOOL, Smith et al., 2019).", ()),
        ):
            with self.subTest(text=text):
                scan = find_citations(
                    (chunk("a", f"Nets are old (Brown 2018). {text}"),), 8,
                    None, RULES, entries)
                self.assertEqual([c.numbers for c in scan.citations[1:]],
                                 [numbers] if numbers else [])
                self.assertEqual(len(scan.unresolved), not numbers)

    def test_organizations_that_the_list_has(self) -> None:
        entries = (*self.ENTRIES, (8, "Net contributors. (2016). Nets."))
        scan = find_citations((chunk(
            "a", "Nets fly (Lee 2019a; Net contributors, 2016). Nets grow, as "
            "Net contributors (2016) say."),), 8, None, RULES, entries)
        self.assertEqual([c.numbers for c in scan.citations], [(2, 8), (8,)])
        self.assertEqual(scan.unresolved, ())

    def test_one_author_alone_who_is_not_in_the_list(self) -> None:
        for text, unresolved, unsure in (
            ("Nets are old (Gray 2017).", ("Gray, 2017",), ()),
            ("Nets are old (Gray, 2017; Xu, 2015; Gray, 2017).",
             ("Gray, 2017", "Xu, 2015"), ()),
            ("Gray (2017) and McGray-Ek (2016) say so.",
             ("Gray, 2017", "McGray-Ek, 2016"), ()),
            # With a year of another work, the list does not have it either.
            ("Nets are old (Brown 2017).", ("Brown, 2017",), ()),
            # Not one family name: less sure.
            ("The Net Office (2017) says so (NET 2016, Ann Gray 2015).", (),
             ("The Net Office, 2017", "NET, 2016", "Ann Gray, 2015")),
            # Initials; a name that is in the entry of this year; a journal.
            ("Nets are old (G 2017; GR 2016; G-R 2015; Wu 2020; Ann Wu 2020).",
             (), ()),
            # "Net" is not in the entry of 2018, which has "Networks".
            ("Nets are old (Ann Ek-Wu 2020; Net 2018; Two 2020).",
             ("Net, 2018", "Two, 2020"), ("Ann Ek-Wu, 2020",)),
            ("See Nets (2017) 12:5, Nets (2016) 12, 5 or Nets (2015) 12(3).",
             (), ()),
            ("See the Journal of Nets & Graphs (2017) 12, 5–9.", (), ()),
        ):
            with self.subTest(text=text):
                passages = (chunk(
                    "a", "Brains are networks (Brown 2018), as Smith et al. "
                    f"(2020) say. {text}\n"),)
                scan = find_citations(passages, 7, None, RULES, tuple(
                    (number, entry.replace("Wu, C. (2020)", "Cho, D. (2020)"))
                    for number, entry in self.ENTRIES))
                self.assertEqual(scan.style, STYLE_AUTHOR_YEAR)
                self.assertEqual(
                    (scan.unresolved, scan.unsure), (unresolved, unsure))
                self.assertEqual(len(scan.citations), 2)

    def test_the_style_that_cites_more_references_wins(self) -> None:
        """Equations, steps and paragraphs can have numbers as well."""

        named = ("Nets grow (Brown 2018; Lee 2019a). Smith et al. (2020) and "
                 "Lee (2019b) agree. ")
        steps = "See [1]. Then [2] as in [1]. [3] and [4], [1], [2], [1]. "
        raised = {"1": ("ofbrown",), "2": ("ofnets",), "3": ("ofgraphs",),
                  "5": ("ofwind",)}
        numbers = "As those of Brown1, of nets2, of graphs3 and of wind5. "
        for text, printed, superscripts, style, works in (
            # More than half of the list is enough if it has no numbers.
            (named + steps, False, None, STYLE_AUTHOR_YEAR, 4),
            (named + steps, True, None, STYLE_BRACKETS, 4),
            (named + "See [1] and [2].", True, None, STYLE_AUTHOR_YEAR, 4),
            (named + "See step (1) to (3).", True, None, STYLE_AUTHOR_YEAR, 4),
            # Equations beyond the list.
            (named + "See (21), (22), (23), (24) and (25).", True, None,
             STYLE_AUTHOR_YEAR, 4),
            (named + numbers, True, raised, STYLE_SUPERSCRIPT, 4),
            (named + "As those of Brown1.", True, raised, STYLE_AUTHOR_YEAR,
             4),
            (steps + "Brown (2018) agrees.", False, None, STYLE_BRACKETS, 4),
            ("Nets grow (1), fly (2) and last (3-5). See those of Brown1.",
             True, raised, STYLE_PARENTHESES, 5),
        ):
            with self.subTest(text=text, printed=printed):
                scan = find_citations(
                    (chunk("a", text),), 7, superscripts, RULES, self.ENTRIES,
                    printed=printed)
                self.assertEqual(scan.style, style)
                self.assertEqual(
                    len({n for c in scan.citations for n in c.numbers}), works)

    def test_numbered_citations_win(self) -> None:
        passages = (chunk(
            "a", "Brains are networks [1]. Graphs [2]. Again [4].\n"
            "Brown (2018) agrees.\n",
        ),)
        scan = find_citations(passages, 7, None, RULES, self.ENTRIES)
        self.assertEqual(scan.style, STYLE_BRACKETS)
        self.assertFalse(scan.citations[0].author_year)
        # Without entries, author-year citations are not looked for.
        passages = (chunk("a", "Brown (2018) agrees.\n"),)
        scan = find_citations(passages, 7, None, RULES)
        self.assertEqual(scan.style, STYLE_NONE)

    def test_incompatible_author_lists_are_not_cited(self) -> None:
        entries = (
            (1, "Brown, A. (2018). A network study. J 1, 2."),
            (2, "Smith, J., & Wu, C. (2020). A different study. J 2, 3."),
        )
        passages = (chunk(
            "a",
            "Brown (2018) identified networks.\n"
            "Smith and Lee (2020) investigated them too.\n",
        ),)
        scan = find_citations(passages, 2, None, RULES, entries)
        self.assertEqual(scan.style, STYLE_AUTHOR_YEAR)
        self.assertEqual([citation.numbers for citation in scan.citations],
                         [(1,)])
        self.assertEqual(scan.unresolved, ("Smith and Lee, 2020",))
        self.assertEqual(scan.uncited, (2,))

    def test_wrapped_author_lists_cite_the_first_author(self) -> None:
        """Use the reconstructed header, not its continuation authors.

        """

        from kilin.tools._shared.references import (
            ReferenceLayout, numbered_reference_entries,
        )
        layout = ReferenceLayout(40000, 5, 3, 12, 5)
        source = (
            "References\n"
            "Adams, A. (2018). A scientific overview. Journal 1, 2.\n"
            "Brown, A., Clark, B.,\n"
            "Ford, C., & Green, D. (2019). New microscopy research. "
            "Journal 3, 4.\n"
            "Cole, C. (2020). A different research article. Journal 5, 6.\n"
        )
        entries = numbered_reference_entries(
            (chunk("a", source),), layout,
        )
        self.assertEqual(len(entries), 3)
        passages = (chunk(
            "b", "Adams (2018) introduced this idea. "
            "Brown et al. (2019) expanded it. "
            "Ford and Green (2019) offered another view.",
        ),)
        scan = find_citations(
            passages, 3, None, RULES,
            tuple((entry.number, entry.text) for entry in entries),
        )
        self.assertEqual(scan.style, STYLE_AUTHOR_YEAR)
        self.assertEqual([c.numbers for c in scan.citations], [(1,), (2,)])
        self.assertEqual(scan.unresolved, ("Ford and Green, 2019",))
        self.assertEqual(scan.uncited, (3,))


class TestSuperscripts(unittest.TestCase):
    """Superscripts count only when the PDF prints them small."""

    TEXT = (
        "Schizophrenia is notably polygenic15 with many variants12,14,16. "
        "Raman systems are portable 17,18, and spectra peak near 1150 "
        "cm 1 in leaves. Samples were split in 3 groups of animals. "
        "The GWAS Catalog72 lists loci.\n"
    )

    def test_font_confirmed_markers(self) -> None:
        superscripts = {
            "15": ("polygenic",),
            "121416": ("variants",),
            "1718": ("portable",),
            "1": ("cm",),
            "72": ("scatalog",),
        }
        passages = (chunk("a", self.TEXT),)
        scan = find_citations(passages, 80, superscripts, RULES)
        self.assertEqual(scan.style, STYLE_SUPERSCRIPT)
        # "cm 1" is an exponent; "3 groups" is not printed small.
        self.assertEqual(
            [c.marker for c in scan.citations],
            ["15", "12,14,16", "17,18", "72"],
        )

    def test_version_numbers_but_not_powers(self) -> None:
        passages = (
            chunk(
                "a",
                "Networks were built with BRAPH 2.087 for all subjects. "
                "Values of 6.87 and counts of 105 cells per well.\n",
            ),
        )
        # The PDF prints 87 small after "BRAPH 2.0", and 5 after "10" (a
        # power); "6.87" and "105" are not printed as citations.
        superscripts = {"87": ("braph2.0",), "5": ("countsof10",)}
        scan = find_citations(passages, 90, superscripts, RULES)
        self.assertEqual([c.numbers for c in scan.citations], [(87,)])

    def test_greek_letters_symbols_and_written_references(self) -> None:
        passages = (
            chunk(
                "a",
                "Values depend on the anomalous exponent α64. The exponent "
                "relates as H = α/212,67. Together with Ref. 50, "
                "these agree. "
                "A grant, Ref. 001-P-00038, paid for it.\n",
            ),
        )
        superscripts = {"64": ("xponentα",), "1267": ("h=α/2",)}
        scan = find_citations(passages, 70, superscripts, RULES)
        self.assertEqual(
            [c.numbers for c in scan.citations], [(64,), (12, 67), (50,)]
        )
        written = scan.citations[2]
        self.assertEqual(
            written.sentence.text[written.start : written.end], "Ref. 50"
        )

    def test_superscript_after_a_symbol(self) -> None:
        passages = (
            chunk(
                "a", "One method based on UNet3+86,87 outperformed others.\n"
            ),
        )
        scan = find_citations(passages, 90, {"8687": ("unet3+",)}, RULES)
        self.assertEqual([c.numbers for c in scan.citations], [(86, 87)])

    def test_exponents_and_subscripts_in_formulas(self) -> None:
        passages = (
            chunk(
                "a",
                "The latent vector follows N (µi, σ2 i) in the encoder. "
                "The variance is log(σ2) for every pixel of the image. "
                "ðsÞ = 1 2\n",
            ),
        )
        superscripts = {"2": ("(µi,σ", "log(σ", "=1"), "1": ("ðsÞ=",)}
        scan = find_citations(passages, 70, superscripts, RULES)
        self.assertEqual(scan.citations, ())

    def test_shorter_pdf_context_at_line_start(self) -> None:
        # The PDF line started at "ples", the text has "samples".
        passages = (chunk("a", "Measured in many samples 19,24,25.\n"),)
        scan = find_citations(passages, 30, {"192425": ("ples",)}, RULES)
        self.assertEqual([c.numbers for c in scan.citations], [(19, 24, 25)])

    def test_bylines_and_exponents_are_not_citations(self) -> None:
        passages = (
            chunk(
                "a",
                "Mite Mijalkov1, Ludvig Storm2, Anna Canal-Garcia1, "
                "Hang Zhao2. The hash has spaces256 of keys.\n",
            ),
        )
        superscripts = {
            "1": ("mijalkov", "garcia"),
            "2": ("storm", "zhao"),
            "256": ("spaces",),
        }
        # Ten references: 256 is far beyond the list, so an exponent.
        scan = find_citations(passages, 10, superscripts, RULES)
        self.assertEqual(scan.citations, ())
        # With brackets, numbers beyond the list are kept and reported.
        brackets = (chunk("a", "One [1]. Two [2]. Twelve [12].\n"),)
        self.assertEqual(
            find_citations(brackets, 10, None, RULES).beyond_list, (12,)
        )

    def test_nature_style_references_units_and_dashes(self) -> None:
        # From three Nature Communications papers: "refs" without a full
        # stop, a citation after a unit, and an em dash after a range.
        passages = (
            chunk(
                "a",
                "The layers number at most three (refs 8,19,20). It turns "
                "for angles above 13 degrees (refs 19,21). Films transmit 97% "
                "at a wavelength above 500 nm23. Here we use reservoir "
                "computing10—a framework that reproduces biological "
                "networks11–14—to study aging. "
                "Areas of 4 cm2 were used.\n",
            ),
        )
        superscripts = {
            "23": ("500nm",),
            "10": ("omputing",),
            "1114": ("networks",),
            "2": ("4cm",),
        }
        scan = find_citations(passages, 40, superscripts, RULES)
        self.assertEqual(
            [c.numbers for c in scan.citations],
            [(8, 19, 20), (19, 21), (23,), (10,), (11, 12, 13, 14)],
        )

    def test_count_in_parentheses_before_a_superscript(self) -> None:
        # "high (3)⁴⁵,⁴⁶": the parenthesis follows no function name, so
        # the digits are a citation; "f(0)²" stays an exponent.
        passages = (
            chunk(
                "a",
                "Expression was high (3)45,46 in the leaves. The value "
                "of f(0)2 was small in every sample.\n",
            ),
        )
        superscripts = {"4546": ("shigh(3)",), "2": ("ofuef(0)",)}
        scan = find_citations(passages, 60, superscripts, RULES)
        self.assertEqual([c.numbers for c in scan.citations], [(45, 46)])

    def test_marker_broken_over_two_lines(self) -> None:
        # "…accumulation⁵⁹⁻" ends a line and "⁶¹" starts the next.
        passages = (
            chunk(
                "a",
                "Stress led to protein accumulation59–\n61 in plants and "
                "more.\n",
            ),
        )
        superscripts = {"59": ("mulation",), "61": ("^inplants",)}
        scan = find_citations(passages, 70, superscripts, RULES)
        self.assertEqual(
            [c.numbers for c in scan.citations], [(59, 60, 61)]
        )
        self.assertEqual(scan.citations[0].marker, "59– 61")
        # The rest not printed small at a line start: only the first part.
        scan = find_citations(passages, 70, {"59": ("mulation",)}, RULES)
        self.assertEqual([c.numbers for c in scan.citations], [(59,)])

    def test_marker_first_on_a_line_at_the_end_of_a_sentence(self) -> None:
        # The PDF tells which digits they are by the text behind them, which
        # is the next sentence here.
        text = ("Stress led to protein accumulation{}. The plants of both "
                "groups grew on.\n")
        for text, superscripts, cited in (
            (text.format("59–\n61"),
             {"59": ("mulation",), "61": ("^.theplan",)}, [(59, 60, 61)]),
            (text.format("\n45,46"), {"4546": ("^.theplan",)}, [(45, 46)]),
            (text.format("\n45,46"), {"4546": ("^.bothcel",)}, []),
            # Behind a unit that has a raised sign of its own.
            ("The limit is 20 mg ml⁻¹\n45,46 in plants.\n",
             {"4546": ("^inplants",)}, [(45, 46)]),
            ("An area of 20 m²\n45,46 in plants.\n",
             {"4546": ("^inplants",)}, [(45, 46)]),
            ("A cube of 20 mm\n45,46 in plants.\n",
             {"4546": ("^inplants",)}, []),
            # Behind a name that ends with a number, but not behind a number.
            ("We measured the protein AtGRP7\n45,46 in plants.\n",
             {"4546": ("^inplants",)}, [(45, 46)]),
            ("We measured group B7\n45,46 in plants.\n",
             {"4546": ("^inplants",)}, []),
            ("We measured all of the 1,200\n45,46 in plants.\n",
             {"4546": ("^inplants",)}, []),
        ):
            with self.subTest(text=text, superscripts=superscripts):
                scan = find_citations(
                    (chunk("a", text),), 70, superscripts, RULES)
                self.assertEqual(
                    [citation.numbers for citation in scan.citations], cited)

    def test_raised_numbers_without_a_comma(self) -> None:
        # Word prints endnotes that stand together like this.
        text = ("Kites fly over the sea1234. Strings hold them23, and tails "
                "help91011 in winds1358 of spring.\n")
        superscripts = {"1234": ("sea",), "23": ("holdthem",),
                        "91011": ("help",), "1358": ("inwinds",)}
        for count, cited in (
            # A list can be read in part, so 23 can be a reference of it.
            (10, [(1, 2, 3, 4), (23,)]),
            (11, [(1, 2, 3, 4), (23,), (9, 10, 11)]),
        ):
            with self.subTest(count=count):
                scan = find_citations(
                    (chunk("a", text),), count, superscripts, RULES)
                self.assertEqual(
                    [citation.numbers for citation in scan.citations], cited)
                self.assertEqual(
                    [citation.marker for citation in scan.citations],
                    [",".join(map(str, numbers)) for numbers in cited])

    def test_sentence_broken_by_a_page_number(self) -> None:
        # The page number "13" sits between the halves of the sentence,
        # and the marker is printed first on the new page.
        passages = (
            chunk("a", "Cells respond to stress through protein\n"),
            chunk("b", "13\n45,46 in leaves. A new sentence starts.\n",
                  line=2),
        )
        superscripts = {"4546": ("^inleaves",)}
        scan = find_citations(passages, 60, superscripts, RULES)
        self.assertEqual([c.numbers for c in scan.citations], [(45, 46)])
        self.assertEqual(
            scan.citations[0].sentence.text,
            "Cells respond to stress through protein 45,46 in leaves.",
        )
        # Inside one passage, with blank lines around the number.
        passages = (
            chunk(
                "a",
                "Cells respond to stress through protein\n\n13\n\n"
                "accumulation45,46 in leaves.\n",
            ),
        )
        scan = find_citations(passages, 60, {"4546": ("mulation",)}, RULES)
        self.assertEqual(
            scan.citations[0].sentence.text,
            "Cells respond to stress through protein accumulation45,46 "
            "in leaves.",
        )

    def test_line_start_digits_need_the_same_following_text(self) -> None:
        # Small digits first on a PDF line ("^…") count only when the text
        # after them agrees: "day 6" elsewhere is not a citation.
        passages = (
            chunk("a", "Samples were taken on day 6 after the stress.\n"),
        )
        superscripts = {"6": ("^departme",)}
        scan = find_citations(passages, 60, superscripts, RULES)
        self.assertEqual(scan.citations, ())

    def test_real_pdf_superscripts(self) -> None:
        runs = superscript_runs(PAPER_FIXTURES / "patil25deep.pdf", RULES)
        # "...real-time monitoring of plants in modern agricultural
        # practices 1,8–14." prints the marker in superscript.
        self.assertIn("1814", runs)
        self.assertTrue(any(c.endswith("ractices") for c in runs["1814"]))

    def test_superscript_after_a_lost_sign(self) -> None:
        """Find the place in the text, which has "□" for the sign."""

        line = b"There were \1 5 cells"
        end = 72 + 5 * len(line)
        page = Page([
            (72, 700, line, 10, 0), (end, 704, b"12", 6, 0),
            (end + 6, 700, b" in it.", 10, 0),
        ])
        runs = superscript_runs(
            make_pdf(page, fonts=[Font("Signs", {1: "H4711"})]), RULES
        )
        self.assertEqual(runs, {"12": ("re5cells",)})
        passages = (chunk("a", "There were □ 5 cells12 in it.\n"),)
        scan = find_citations(passages, 20, runs, RULES)
        self.assertEqual([c.numbers for c in scan.citations], [(12,)])

    def test_superscript_in_a_row_of_a_table(self) -> None:
        """Find the place, whose line in the PDF has no "|"."""

        passages = (chunk(
            "a", "Place | Study | Mice\nLund | Ada12 | 20\n",
        ),)
        runs = {"12": ("lundada",)}
        scan = find_citations(passages, 20, runs, RULES)
        self.assertEqual([c.numbers for c in scan.citations], [(12,)])

    def test_unreadable_pdf_has_no_superscripts(self) -> None:
        self.assertEqual(superscript_runs(Path("missing.pdf"), RULES), {})


if __name__ == "__main__":
    unittest.main()
