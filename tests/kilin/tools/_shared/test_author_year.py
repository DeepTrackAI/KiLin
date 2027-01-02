"""Unit tests for author-year citations and their reference entries.

Check which markers are found and what they cite, how the authors of entries
are read in every style, how entries are keyed, how suffixes are given, and
how works resolve.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

import time
import unittest

from kilin.tools._shared.author_year import (
    CitedWork,
    entry_key,
    entry_keys,
    find_markers,
    normalized_name,
    only_head,
    organizations_in,
    read_head,
    resolve,
    usual_form,
)


def _cited(text: str) -> list[tuple[str, str, int | None, str, str]]:
    """Return what each marker in a text cites.

    Parameters
    ----------
    text: str
        The text.

    Returns
    -------
    list[tuple[str, str, int | None, str, str]]
        First and second author, author count, year and suffix of each
        work, in order.

    """

    return [
        (work.first, work.second, work.authors, work.year, work.suffix)
        for marker in find_markers(text)
        for work in marker.works
    ]


class TestMarkers(unittest.TestCase):

    def test_parenthetical(self) -> None:
        for text, cited in (
            ("as shown (Smith 2020).", [("smith", "", 1, "2020", "")]),
            ("as shown (Smith, 2020).", [("smith", "", 1, "2020", "")]),
            ("(Smith et al., 2020; Lee and Wu 2019a, b)",
             [("smith", "", 3, "2020", ""), ("lee", "wu", 2, "2019", "a"),
              ("lee", "wu", 2, "2019", "b")]),
            ("(e.g., Smith & Lee, 2020, p. 5; see also Brown 2018)",
             [("smith", "lee", 2, "2020", ""),
              ("brown", "", 1, "2018", "")]),
            ("(Smith 2020, Lee 2021)",
             [("smith", "", 1, "2020", ""), ("lee", "", 1, "2021", "")]),
            ("(Smith 2020 for a review)", [("smith", "", 1, "2020", "")]),
            ("(Smith, Lee and Wu 2020)", [("smith", "lee", 3, "2020", "")]),
            ("(Abel, et al., 2019; Abel, Brook, et al., 2018)",
             [("abel", "", 3, "2019", ""), ("abel", "brook", 3, "2018", "")]),
            ("(Abel and colleagues, 2019; Brook & co-workers 2016)",
             [("abel", "", None, "2019", ""),
              ("brook", "", None, "2016", "")]),
            ("(Abel/Brook 2019; Cole/Dunn/Ek 2018)",
             [("abel", "brook", 2, "2019", ""),
              ("cole", "dunn", 3, "2018", "")]),
            ("(Abel 2019: 17; Brook 2016: 17–19; Cole, 2018:5ff.)",
             [("abel", "", 1, "2019", ""), ("brook", "", 1, "2016", ""),
              ("cole", "", 1, "2018", "")]),
            ("(García López 2015)", [("lopez", "", 1, "2015", "")]),
            ("(O’Brien 2020)", [("obrien", "", 1, "2020", "")]),
            ("(Schrödinger 1926)", [("schrodinger", "", 1, "1926", "")]),
            ("(Hooke 1678; Euler, 1744)",
             [("hooke", "", 1, "1678", ""), ("euler", "", 1, "1744", "")]),
            ("(Smith n.d.)", [("smith", "", 1, "n.d.", "")]),
            ("(Abel, 1950/2019; Brook 1990a)",
             [("abel", "", 1, "1950/2019", ""),
              ("brook", "", 1, "1990", "a")]),
            ("(Smith, in press)", [("smith", "", 1, "in press", "")]),
            ("(data from Wang et al., 2020)", [("wang", "", 3, "2020", "")]),
            ("(e.g. the unified atlas, Chon et al.,\n2019)",
             [("chon", "", 3, "2019", "")]),
            ("(GitHub repository; Musy et al., 2019)",
             [("musy", "", 3, "2019", "")]),
            ("(data from Winnubst et al., 2019, downloaded from x.org, "
             "Ascoli et al., 2007)",
             [("winnubst", "", 3, "2019", ""), ("ascoli", "", 3, "2007", "")]),
            ("(Oh et al., 2014; Arganda-\nCarreras et al., 2018)",
             [("oh", "", 3, "2014", ""),
              ("argandacarreras", "", 3, "2018", "")]),
            ("(Tyson et al., 2020a; Fu¨rth et al., 2018)",
             [("tyson", "", 3, "2020", "a"), ("furth", "", 3, "2018", "")]),
            ("(In Tyson et al., 2020a)", [("tyson", "", 3, "2020", "a")]),
            ("(Hunter, 2007; The pandas development team, 2020)",
             [("hunter", "", 1, "2007", ""),
              ("the pandas development team", "", 1, "2020", "")]),
        ):
            with self.subTest(text=text):
                self.assertEqual(_cited(text), cited)

    def test_narrative(self) -> None:
        for text, shown, cited in (
            ("Smith et al. (2020) showed", "Smith et al. (2020)",
             [("smith", "", 3, "2020", "")]),
            ("Smith and Lee (2020a, 2021) argued", "Smith and Lee "
             "(2020a, 2021)", [("smith", "lee", 2, "2020", "a"),
                               ("smith", "lee", 2, "2021", "")]),
            ("(Castro de la Peña, 2019)", "(Castro de la Peña, 2019)",
             [("pena", "", 1, "2019", "")]),
            ("as in van den Heuvel et al. (2016).",
             "van den Heuvel et al. (2016)", [("heuvel", "", 3, "2016", "")]),
            ("However, Smith and Lee (2020) found", "Smith and Lee (2020)",
             [("smith", "lee", 2, "2020", "")]),
            ("Recently, Smith et al. (2020) reported", "Smith et al. (2020)",
             [("smith", "", 3, "2020", "")]),
            ("Smith’s (2020) model", "Smith’s (2020)",
             [("smith", "", 1, "2020", "")]),
            ("Smith et al.(2020) showed", "Smith et al.(2020)",
             [("smith", "", 3, "2020", "")]),
            ("Abel and colleagues (2019) fly", "Abel and colleagues (2019)",
             [("abel", "", None, "2019", "")]),
            ("Abel/Brook (2019: 17) fly", "Abel/Brook (2019: 17)",
             [("abel", "brook", 2, "2019", "")]),
            ("Smith (2020, Theorem 1.2) showed", "Smith (2020, Theorem 1.2)",
             [("smith", "", 1, "2020", "")]),
            ("Smith (2020, and references therein) showed",
             "Smith (2020, and references therein)",
             [("smith", "", 1, "2020", "")]),
        ):
            with self.subTest(text=text):
                markers = find_markers(text)
                self.assertEqual([m.text for m in markers], [shown])
                self.assertEqual(text[markers[0].start:markers[0].end],
                                 shown)
                self.assertEqual(_cited(text), cited)

    def test_square_brackets(self) -> None:
        for text, shown, cited in (
            ("Kites fly [Abel et al. 2019; Brook and Cole 2016a, b].",
             ["[Abel et al. 2019; Brook and Cole 2016a, b]"],
             [("abel", "", 3, "2019", ""), ("brook", "cole", 2, "2016", "a"),
              ("brook", "cole", 2, "2016", "b")]),
            ("As Abel et al. [2019] and Brook [2016, p. 5] say,",
             ["Abel et al. [2019]", "Brook [2016, p. 5]"],
             [("abel", "", 3, "2019", ""), ("brook", "", 1, "2016", "")]),
            ("The World Bank [2020] and kites [Wind Office 2018]",
             ["The World Bank [2020]", "[Wind Office 2018]"],
             [("the world bank", "", 1, "2020", ""),
              ("wind office", "", 1, "2018", "")]),
            ("Kites fly (see, e.g., [Abel 2019; Brook 2016; Cole 2018]).",
             ["[Abel 2019; Brook 2016; Cole 2018]"],
             [("abel", "", 1, "2019", ""), ("brook", "", 1, "2016", ""),
              ("cole", "", 1, "2018", "")]),
            ("Kites fly [though not in winter (Abel 2019), we think].",
             ["(Abel 2019)"], [("abel", "", 1, "2019", "")]),
            ("Kites fly (Abel 2019; see Figure 2 [left]).",
             ["(Abel 2019; see Figure 2 [left])"],
             [("abel", "", 1, "2019", "")]),
            ("Kites fly [Abel 2019; see Figure 2 (left)].",
             ["[Abel 2019; see Figure 2 (left)]"],
             [("abel", "", 1, "2019", "")]),
            ("Kites fly [3], [in 2019], [Figure 2019], since [2019].", [],
             []),
        ):
            with self.subTest(text=text):
                self.assertEqual([m.text for m in find_markers(text)], shown)
                self.assertEqual(_cited(text), cited)

    def test_name_with_a_particle_inside(self) -> None:
        (marker,) = find_markers("as shown (Castro de la Peña, 2019)")
        self.assertEqual(marker.works[0].cited_as, "Castro de la Peña, 2019")

    def test_names_of_organizations_that_the_list_has(self) -> None:
        """Nothing else tells "Kite contributors" from other words."""

        names = organizations_in((
            "Kite contributors. (2019). Kites. https://kites.example",
            "Museum of Strings. 2018. Silk. Skagen.", "KO (2017) Winds.",
            "Abel, R. (2016). Kites.", "a line of its own",
        ))
        self.assertEqual(names, ["Kite contributors", "Museum of Strings"])
        for text, shown, cited in (
            ("They fly (Kite contributors, 2019).",
             ["(Kite contributors, 2019)"],
             [("kite contributors", "", 1, "2019", "")]),
            ("They fly (Museum of Strings, 2018).",
             ["(Museum of Strings, 2018)"],
             [("museum of strings", "", 1, "2018", "")]),
            ("They fly (see Abel 2016; kite\ncontributors 2019).",
             ["(see Abel 2016; kite\ncontributors 2019)"],
             [("abel", "", 1, "2016", ""),
              ("kite contributors", "", 1, "2019", "")]),
            ("Kite contributors (2019) and the Museum of Strings (2018) say",
             ["Kite contributors (2019)", "Museum of Strings (2018)"],
             [("kite contributors", "", 1, "2019", ""),
              ("museum of strings", "", 1, "2018", "")]),
        ):
            with self.subTest(text=text):
                found = find_markers(text, names)
                self.assertEqual([marker.text for marker in found], shown)
                self.assertEqual([
                    (work.first, work.second, work.authors, work.year,
                     work.suffix) for marker in found for work in marker.works
                ], cited)
        self.assertEqual(find_markers("Kite contributors (2019) say"), [])

    def test_not_citations(self) -> None:
        for text in ("(Phase 2020)", "(n = 2020)", "(Figure 2020)",
                     "In 2020 (Table 1) we", "(see below)",
                     "since (2020)", "(March 2020)"):
            with self.subTest(text=text):
                self.assertEqual(find_markers(text), [])

    def test_organizational_authors_keep_their_identity(self) -> None:
        for text, expected in (
            ("(The pandas development team, 2020)",
             "the pandas development team"),
            ("(The PyTorch development team, 2020)",
             "the pytorch development team"),
            ("The pandas development team (2020) reported",
             "the pandas development team"),
            ("World Health Organization (2020) reported",
             "world health organization"),
            ("(World Health Organization 2020)",
             "world health organization"),
        ):
            with self.subTest(text=text):
                markers = find_markers(text)
                self.assertEqual(len(markers), 1)
                self.assertEqual(markers[0].works[0].first, expected)
                self.assertEqual(markers[0].works[0].authors, 1)

    def test_short_and_linked_organizational_names(self) -> None:
        """Retain corporate identities without changing personal names.

        """

        for name in (
            "European Commission", "Federal Commission", "United Nations",
            "African Nations", "National Institutes of Health",
            "Department of Health", "World Bank",
            "Centers for Disease Control and Prevention",
        ):
            expected = name.casefold()
            for text in (
                f"({name}, 2020)",
                f"(e.g., {name}, 2020)",
                f"{name} (2020) reported",
            ):
                with self.subTest(text=text):
                    markers = find_markers(text)
                    self.assertEqual(len(markers), 1)
                    self.assertEqual(len(markers[0].works), 1)
                    self.assertEqual(markers[0].works[0].first, expected)
                    self.assertEqual(markers[0].works[0].authors, 1)
        for text, expected in (
            ("(García López 2015)", ("lopez", "", 1)),
            ("(van den Heuvel 2020)", ("heuvel", "", 1)),
            ("Smith and Lee (2020) found", ("smith", "lee", 2)),
        ):
            with self.subTest(text=text):
                work = find_markers(text)[0].works[0]
                self.assertEqual(
                    (work.first, work.second, work.authors), expected
                )


class TestHeads(unittest.TestCase):
    """Read the authors with which a reference begins, in every style."""

    def _check(self, form: str, cases: tuple) -> None:
        for text, names, authors, year, rest in cases:
            with self.subTest(text=text):
                head = read_head(text)
                self.assertIsNotNone(head)
                self.assertEqual(
                    (head.form, head.names, head.authors,
                     head.year + head.suffix),
                    (form, names, authors, year),
                )
                self.assertEqual(text[head.end:head.end + len(rest)], rest)

    def test_surname_and_initials_with_a_comma(self) -> None:
        self._check("comma", (
            ("Abel, R. T., Brook, M., & Cole, S. (2019a). Kites.",
             ("Abel", "Brook", "Cole"), 3, "2019a", ". Kites."),
            ("Abel, R.T. and Brook, M. (2019) ‘Kites’", ("Abel", "Brook"), 2,
             "2019", " ‘Kites’"),
            ("Abel,R.T. et al. (2019) Kites.", ("Abel",), 3, "2019",
             " Kites."),
            ("Abel, R. T., M. Brook, and S. Cole, 2019: Kites.",
             ("Abel", "Brook", "Cole"), 3, "2019", ": Kites."),
            ("ABEL, R., AND M. NG (2019): “Kites,”", ("ABEL", "NG"), 2,
             "2019", ": “Kites,”"),
            ("ABEL, R. AND NG, M. (2019): “Kites,”", ("ABEL", "NG"), 2,
             "2019", ": “Kites,”"),
            ("Abel, RT & Brook, M 2019, ‘Kites’", ("Abel", "Brook"), 2,
             "2019", ", ‘Kites’"),
            ("Abel, R., & Brook, M. (Eds.). (2019). Kites.",
             ("Abel", "Brook"), 2, "2019", ". Kites."),
            ("Abel, R., Brook, M., . . . Young, Z. (2019). Kites.",
             ("Abel", "Brook", "Young"), 3, "2019", ". Kites."),
            ("Abel, R., … & Young, Z. (2019). Kites.", ("Abel", "Young"), 2,
             "2019", ". Kites."),
            ("Abel, R. & Brook, M. Kites in spring. Wind 3, 4 (2019).",
             ("Abel", "Brook"), 2, "", " Kites in spring."),
            ("Abel, R., Jr., & Brook Jr., M. (2019). Kites.",
             ("Abel", "Brook"), 2, "2019", ". Kites."),
            ("Abel Jr, R., & Brook, M. Jr (2019). Kites.",
             ("Abel", "Brook"), 2, "2019", ". Kites."),
            ("de la Fuente, P., ’t Hart, J.-P., d’Orsay, J-P., 2019. Kites.",
             ("de la Fuente", "’t Hart", "d’Orsay"), 3, "2019", ". Kites."),
            ("Abel, R., deBrook, M., Cole, S., 2019. Kites.",
             ("Abel", "deBrook", "Cole"), 3, "2019", ". Kites."),
            ("Abel, R., Brook, Mary K., 2019. Kites.", ("Abel", "Brook"), 2,
             "2019", ". Kites."),
            ("Kolk, J. van der and Brook, M. 2019. Kites.",
             ("Kolk", "Brook"), 2, "2019", ". Kites."),
            ("Abel, R./Brook, M. (2019): Kites.", ("Abel", "Brook"), 2,
             "2019", ": Kites."),
            ("Abel, R., Brook, M., Mar. 2019. Kites.", ("Abel", "Brook"), 2,
             "2019", ". Kites."),
            ("Abel, R., March 2019a. Kites.", ("Abel",), 1, "2019a",
             ". Kites."),
            ("Abel, R. (in press). Kites.", ("Abel",), 1, "in press",
             ". Kites."),
            ("Abel, R. (n. d.). Kites.", ("Abel",), 1, "n.d.", ". Kites."),
            ("Abel, R. (2019, March 3). Kites.", ("Abel",), 1, "2019",
             ". Kites."),
        ))

    def test_surname_and_initials_without_a_comma(self) -> None:
        self._check("space", (
            ("Abel RT, Brook M. Kites in spring. Wind. 2019;3:4.",
             ("Abel", "Brook"), 2, "", ". Kites in"),
            ("Abel RT, Brook M (2019) Kites.", ("Abel", "Brook"), 2, "2019",
             " Kites."),
            ("Abel RT, Brook M (submitted) Kites.", ("Abel", "Brook"), 2,
             "submitted", " Kites."),
            ("Abel RT & Brook M (2019). Kites.", ("Abel", "Brook"), 2, "2019",
             ". Kites."),
            ("Abel R T and Brook M 2019 Kites Wind 3 4", ("Abel", "Brook"), 2,
             "2019", " Kites Wind"),
            ("Abel R. T., Brook M., 2019, Wind, 3, 4", ("Abel", "Brook"), 2,
             "2019", ", Wind"),
            ("Abel RT Jr, van den Brook MP. Kites.", ("Abel", "van den Brook"),
             2, "", ". Kites."),
            ("Abel RT, Brook M, et al. Kites.", ("Abel", "Brook"), 3, "",
             " Kites."),
            ("Abel RT, Mary Brook, Cole S (2019) Kites.",
             ("Abel", "Brook", "Cole"), 3, "2019", " Kites."),
            # A PDF can lose the space behind an accent.
            ("RenéR, Brook M (2019) Kites.", ("René", "Brook"), 2, "2019",
             " Kites."),
        ))

    def test_surname_and_full_name(self) -> None:
        self._check("given", (
            ("Abel, Ruth T., and Mia Brook. 2019. “Kites.”",
             ("Abel", "Brook"), 2, "2019", ". “Kites.”"),
            ("Abel, Ruth, Mia Brook, and Sam Cole. “Kites.” Wind 3 (2019).",
             ("Abel", "Brook", "Cole"), 3, "", ". “Kites.”"),
            ("Abel, Ruth, Mia Brook, Sam Cole, and Ina Dunn. 2019. “Kites.”",
             ("Abel", "Brook", "Cole", "Dunn"), 3, "2019", ". “Kites.”"),
            ("Abel, Ruth, Brook, Mia K., Kolk, Jan van der, 2019. Kites.",
             ("Abel", "Brook", "Kolk"), 3, "2019", ". Kites."),
            ("Abel, Ruth TM., Brook, M., Cole, S., 2019. Kites.",
             ("Abel", "Brook", "Cole"), 3, "2019", ". Kites."),
            ("Abel, Ruth; et al. (2019): Kites.", ("Abel",), 3, "2019",
             ": Kites."),
            ("Abel, Ruth; Castro Pérez, Luis (2019): Kites.",
             ("Abel", "Castro Pérez"), 2, "2019", ": Kites."),
            ("Castro Pérez, Luis Juan. 2019. Kites.", ("Castro Pérez",), 1,
             "2019", ". Kites."),
            ("Abel, R John, Brook, Mia, 2019. Kites.", ("Abel", "Brook"), 2,
             "2019", ". Kites."),
            ("Abel, Ruth 2019. Kites.", ("Abel",), 1, "2019", ". Kites."),
            ("Abel, Ruth / Brook, Mia (2019): Kites.", ("Abel", "Brook"), 2,
             "2019", ": Kites."),
        ))

    def test_names_as_they_are_spoken(self) -> None:
        self._check("spoken", (
            ("Ruth T. Abel, Mia Brook, and Sam Cole. 2019. Kites.",
             ("Abel", "Brook", "Cole"), 3, "2019", ". Kites."),
            # The first two alone could be "Surname, Given Names".
            ("Ruth Abel, Mia Brook, and Sam Cole. Kites in spring. 2019.",
             ("Abel", "Brook", "Cole"), 3, "", ". Kites in"),
            ("Ruth Abel, Brook M, Cole S (2019) Kites.",
             ("Abel", "Brook", "Cole"), 3, "2019", " Kites."),
            ("Ruth Abel and Mia de la Fuente. Kites in spring. 2019.",
             ("Abel", "de la Fuente"), 2, "", ". Kites in"),
            ("R. T. Abel and M. Ng. Kites in spring. Wind, 2019.",
             ("Abel", "Ng"), 2, "", ". Kites in"),
            # The surname is on the next line.
            ("R. T. Abel and M. B.", ("Abel",), None, "", " and M. B."),
            ("R.T. Abel. Kites in spring. Wind, 2019.", ("Abel",), 1, "",
             ". Kites in"),
            ("Ruth O’Neill and Mia Brook Jr. 2019. Kites.",
             ("O’Neill", "Brook"), 2, "2019", ". Kites."),
        ))

    def test_organizations(self) -> None:
        self._check("group", (
            ("World Kite Board. (2019). Kites.", ("World Kite Board",), None,
             "2019", ". Kites."),
            ("World Kite Board. Kites in spring. 2019.",
             ("World Kite Board",), None, "", ". Kites in"),
            ("World Kite Board 2019, Kites", ("World Kite Board",), None,
             "2019", ", Kites"),
            ("The kite development team. 2019. Kites.",
             ("The kite development team",), None, "2019", ". Kites."),
            ("Ministry of Wind, Water and Sand (2019). Kites.",
             ("Ministry of Wind, Water and Sand",), None, "2019", ". Kites."),
            ("U.S. Office of Kites. 2019. Kites.", ("U.S. Office of Kites",),
             None, "2019", ". Kites."),
            ("WHO (2019) Kites.", ("WHO",), None, "2019", " Kites."),
            ("The kite development team (2019) Kites.",
             ("The kite development team",), None, "2019", " Kites."),
            ("Society of the Kites de la Fuente (2019) Kites.",
             ("Society of the Kites de la Fuente",), None, "2019", " Kites."),
            ("Map of the windy beaches. (2019). Sand.",
             ("Map of the windy beaches",), None, "2019", ". Sand."),
            ("van den Brook. 2019. Kites.", ("van den Brook",), None, "2019",
             ". Kites."),
            # Their short name, and both.
            ("KITE: Report on strings. Sand, 2019.", ("KITE",), None, "",
             ": Report"),
            ("KO/SB: Winds of the north. Skagen, 2019.", ("KO", "SB"), 2, "",
             ": Winds"),
            ("Kite Office (KO). (2019). Kites.", ("Kite Office",), None,
             "2019", ". Kites."),
            ("KO (Kite Office of Skagen), 2019. Kites.", ("KO",), None,
             "2019", ". Kites."),
        ))

    def test_names_without_first_names(self) -> None:
        """A list can have them as they are cited."""

        self._check("group", (
            ("Abel et al. (2019). Kites.", ("Abel",), 3, "2019", ". Kites."),
            ("Abel, & Brook. (2019). Kites.", ("Abel", "Brook"), 2, "2019",
             ". Kites."),
        ))

    def test_authors_that_are_not_read(self) -> None:
        """Their number is not known then, but the date behind them is.

        """

        for text, names, year in (
            ("Abel, R., and the Kite Study Group (2019). Kites.",
             ("Abel",), "2019"),
            ("Abel, R., for the Kite Study Group, 2019. Kites.", ("Abel",),
             "2019"),
            ("Abel RT, Brook M, for the Kite Study Group. Kites. 2019.",
             ("Abel", "Brook"), ""),
            # A title, and not the name of a group.
            ("Abel R, Brook M, Kites and how they fly, 2019.",
             ("Abel", "Brook"), ""),
            # A title behind a comma has no authors.
            ("R. T. Abel, Kites in spring, J. Wind, 3, 4 (2019).", ("Abel",),
             ""),
        ):
            with self.subTest(text=text):
                head = read_head(text)
                self.assertEqual((head.names, head.authors, head.year),
                                 (names, None, year))
        # Three are known to be many.
        head = read_head("Abel R, Brook M, Cole S, and the Kite Group. Wind.")
        self.assertEqual(head.authors, 3)

    def test_authors_and_no_more(self) -> None:
        for text, whole in (
            ("Abel, R. (2019).", True), ("Abel RT, Brook M.", True),
            ("World Kite Board. 2019.", True),
            # The last author goes on in the next line.
            ("Abel, R., Brook, M., and C. D.-E.", True),
            ("Abel, Ruth, and Mia", True), ("Abel, R., Brook,", True),
            ("Abel, R. (2019). Kites", False), ("Abel RT. Kites.", False),
            # A title behind a comma.
            ("Abel, R., Kites and how they fly in Spring, 2019.", False),
            ("of kites", False),
        ):
            with self.subTest(text=text):
                self.assertEqual(only_head(text), whole)

    def test_words_that_are_no_authors(self) -> None:
        for text in (
            "the kites of spring. 2019.", "12, 34–56.", "", "Kites",
            "Kites in spring and how they fly over the dunes. Wind, 2019.",
            "Sci Wind 2019;3:4–5.", "The song of kites: 1950 to 2000. Wind",
            "March 2019, 11(10). Wind and sand",
            "research on kites in spring. Wind, 2019.",
            "We fly them on the beach, as Abel (2019) has shown.",
            "Rules for kites on the beach, City of Skagen, 2019.",
            "In Abel, R., Kites of the north (pp. 3–4). Sand Press.",
            "The office counts all kites, see https://kites.example/all",
            "NOTE: all kites fly.",
        ):
            with self.subTest(text=text):
                self.assertIsNone(read_head(text))

    def test_the_form_of_the_list_decides(self) -> None:
        text = "Abel R. Kites. Wind 3, 4, 2019."
        self.assertEqual(read_head(text).names, ("Kites",))
        self.assertEqual(read_head(text, "space").names, ("Abel",))
        # It is no rule: one reference can have another form.
        self.assertEqual(read_head("Abel, R. Kites.", "space").names,
                         ("Abel",))

    def test_usual_form(self) -> None:
        texts = ("World Kite Board. 2019. Kites.", "WHO (2019) Kites.",
                 "World Sand Board. 2019. Sand.", "Abel RT, Brook M. Kites.",
                 "Cole S, Dunn I. Sand.", "Abel, R. Wind.", "the wind")
        self.assertEqual(usual_form(map(read_head, texts)), "space")
        self.assertEqual(usual_form([None, read_head(texts[0])]), "")

    def test_many_authors_are_read_in_no_time(self) -> None:
        names = ", ".join(f"Ruth T. Abel{'o' * (n % 7)}" for n in range(400))
        start = time.perf_counter()
        self.assertEqual(len(read_head(f"{names}, x 2019").names), 400)
        self.assertLess(time.perf_counter() - start, 2)


class TestEntries(unittest.TestCase):

    def test_styles(self) -> None:
        for entry, key in (
            ("Smith, J. A., Lee, B., & Wu, C. (2020). Title. J, 1, 2–3.",
             ("smith", "lee", 3, "2020", "")),
            ("Smith, J. A., & Lee, B. (2020a). Title.",
             ("smith", "lee", 2, "2020", "a")),
            ("Smith JA, Lee B. Title. J Biol. 2020;12:3-4.",
             ("smith", "lee", 2, "2020", "")),
            ("Smith, J. & Lee, B. Title of the paper. Nature 1, 2 (2020).",
             ("smith", "lee", 2, "2020", "")),
            ("Smith, John A., and Bo Lee. 2020. “Title.” Journal 1: 2.",
             ("smith", "lee", 2, "2020", "")),
            ("van den Heuvel MP, Sporns O. Rich. J Neurosci. 2011;31:1.",
             ("heuvel", "sporns", 2, "2011", "")),
            ("Smith, J., et al. (2019). Title.", ("smith", "", 3, "2019", "")),
            ("Smith, J. (n.d.). Unpublished.", ("smith", "", 1, "n.d.", "")),
            ("Hunter JD. 2007. Matplotlib. CiSE 9:90–95.",
             ("hunter", "", 1, "2007", "")),
            ("Ding S-L, Royall JJ. 2016. An atlas. J Comp Neurol 524:3.",
             ("ding", "royall", 2, "2016", "")),
            ("Fürth D, Vaissière T, Tzortzi O. 2018. A framework. N 21:1.",
             ("furth", "vaissiere", 3, "2018", "")),
            ("Tyson AL, Rousseau CV. 2020b. brainreg. Zenodo.",
             ("tyson", "rousseau", 2, "2020", "b")),
            ("The pandas development team. 2020. Pandas. Zenodo. 1.2.3.",
             ("the pandas development team", "", None, "2020", "")),
            ("The PyTorch development team. 2020. PyTorch. Zenodo.",
             ("the pytorch development team", "", None, "2020", "")),
            ("World Health Organization. 2020. Global health. Geneva.",
             ("world health organization", "", None, "2020", "")),
            ("van den Heuvel. 2020. Rich clubs in brain networks.",
             ("heuvel", "", None, "2020", "")),
            ("Kite contributors. 2020. Kites. Zenodo.",
             ("kite contributors", "", None, "2020", "")),
            ("García López. 2015. A study of brain systems.",
             ("lopez", "", 1, "2015", "")),
            ("Smith JA. 2020. A comment on (2018) findings. J Biol.",
             ("smith", "", 1, "2020", "")),
            ("Smith, J. (2020). A comment on (2018) findings.",
             ("smith", "", 1, "2020", "")),
            ("Tyson AL, Rousseau CV. 2020b. Notes on (2018) methods.",
             ("tyson", "rousseau", 2, "2020", "b")),
        ):
            with self.subTest(entry=entry):
                found = entry_key(7, entry)
                self.assertEqual(
                    (found.first, found.second, found.authors, found.year,
                     found.suffix), key,
                )
                self.assertEqual(found.number, 7)
        key = entry_key(1, "Abel, R. (1950/2019b). Kites. Sand Press.")
        self.assertEqual((key.year, key.suffix), ("1950/2019", "b"))

    def test_label_in_front_of_an_entry(self) -> None:
        for label, cited in (
            ("Abel, 2019", ("abel", "", 1, "2019", "")),
            ("Abel and Brook, 2019b", ("abel", "brook", 2, "2019", "b")),
            ("Abel et al., 2018", ("abel", "", 3, "2018", "")),
            ("KO, 2018", ("ko", "", 1, "2018", "")),
            # None that is cited by: the entry counts.
            ("in Danish", ("cole", "dunn", 2, "2017", "")),
        ):
            with self.subTest(label=label):
                key = entry_key(
                    3, f"[{label}] Cole, S. and Dunn, I. (2017). Kites.")
                self.assertEqual(
                    (key.number, key.first, key.second, key.authors, key.year,
                     key.suffix), (3, *cited))

    def test_year_behind_the_title(self) -> None:
        """The last year counts that is no other date and no number.

        """

        for entry, year in (
            ("Abel, R. Kites since 1950. Wind 3, 1999–2004 (2019).", "2019"),
            ("Abel, Ruth. “Kites of (1901).” Wind, vol. 3, 2019, pp. 4–5.",
             "2019"),
            ("Abel RT. Kites. Wind. 2019;3:4. Epub 2018 Dec 3.", "2019"),
            ("Abel RT. Kites [Internet]. 2019 [cited 2023 May 3].", "2019"),
            ("Ruth Abel. Kites. Wind, 2019. Accessed May 3, 2023.", "2019"),
            ("R. Abel. Kites. Wind, 2019. https://wind.example/2021/k",
             "2019"),
            ("Abel RT. 1950–2000, fifty years of kites. Wind, 2019.", "2019"),
            ("R. Abel. Kites. Wind, 2019b. doi:10.1000/j.2020.1.2", "2019b"),
        ):
            with self.subTest(entry=entry):
                key = entry_key(1, entry)
                self.assertEqual((key.first, key.year + key.suffix),
                                 ("abel", year))
        key = entry_key(1, "Abel, R. Kites. Wind 3, 1999–2004.")
        self.assertEqual((key.first, key.year), ("abel", ""))

    def test_one_name_in_a_list_of_another_form(self) -> None:
        keys = entry_keys([
            (1, "Abel RT, Brook M. Kites in spring. Wind. 2019;3:4."),
            (2, "Cole S. Sand. Wind. 2020;5:6."),
            (3, "Dunn P, Ek L. Water and kites. Wind. 2021;7:8."),
        ])
        self.assertEqual([key.first for key in keys], ["abel", "cole", "dunn"])

    def test_short_organizational_entry_heads(self) -> None:
        """Keep full corporate names from common year-bearing headers.

        """

        for name in (
            "European Commission", "Federal Commission", "United Nations",
            "African Nations", "National Institutes of Health",
            "Department of Health", "World Bank",
            "Centers for Disease Control and Prevention",
        ):
            for entry in (
                f"{name}. 2020. A report on global research.",
                f"{name} (2020). A report on global research.",
            ):
                with self.subTest(entry=entry):
                    key = entry_key(7, entry)
                    self.assertIsNotNone(key)
                    self.assertEqual(key.first, name.casefold())
        self.assertEqual(
            entry_key(7, "García López. 2015. A study.").first, "lopez"
        )

    def test_suffixes_in_list_order(self) -> None:
        keys = entry_keys([
            (1, "Lee, B. (2019). One."), (2, "Lee, B. (2019). Two."),
            (3, "Lee, B., & Wu, C. (2019). Three."),
            (4, "Ode, D. (2018b). Four."), (5, "Ode, D. (2018a). Five."),
        ])
        self.assertEqual([(k.number, k.suffix) for k in keys],
                         [(1, "a"), (2, "b"), (3, ""), (4, "b"), (5, "a")])

    def test_normalized_name(self) -> None:
        self.assertEqual(normalized_name("van den Heuvel"), "heuvel")
        self.assertEqual(normalized_name("García-López"), "garcialopez")
        self.assertEqual(normalized_name("O’Brien"), "obrien")
        self.assertEqual(normalized_name("Fu¨rth"), "furth")
        self.assertEqual(normalized_name("Fu¨ rth"), "furth")
        self.assertEqual(normalized_name("Rı´o"), "rio")
        self.assertEqual(normalized_name("Arganda-\nCarreras"),
                         "argandacarreras")
        self.assertEqual(normalized_name(""), "")


class TestResolve(unittest.TestCase):

    def setUp(self) -> None:
        self.keys = entry_keys([
            (1, "Lee, B. (2019). One."), (2, "Lee, B. (2019). Two."),
            (3, "Smith, J., & Lee, B. (2020). Three."),
            (4, "Smith, J., Wu, C., & Ode, D. (2020). Four."),
            (5, "Smith, J., & Wu, C. (2020). Five."),
        ])

    def _work(self, first, second, authors, year, suffix=""):
        return CitedWork(first, second, authors, year, suffix, "")

    def test_resolved_ambiguous_and_missing(self) -> None:
        for work, numbers in (
            (self._work("lee", "", 1, "2019", "b"), (2,)),
            (self._work("lee", "", 1, "2019"), (1, 2)),
            (self._work("smith", "wu", 2, "2020"), (5,)),
            (self._work("smith", "", 3, "2020"), (4,)),
            # A single-author work cannot match multi-author entries.
            (self._work("smith", "", 1, "2020"), ()),
            (self._work("smith", "", 1, "2021"), ()),
            (self._work("brown", "", 1, "2019"), ()),
        ):
            with self.subTest(work=work):
                self.assertEqual(resolve(work, self.keys), numbers)

    def test_names_that_a_line_divides(self) -> None:
        keys = entry_keys([
            (1, "McAbel, R., & Brookström, M. (2019). Kites."),
            (2, "Abel-Brook, R., Ek, L., & Falk, N. (2020). Tails."),
            (3, "Danish Kite Society. (2018). Rules."),
        ])
        for text, number, cited_as in (
            ("(Mc-\nAbel and Brook-\nström, 2019)", 1,
             "Mc-Abel and Brookström, 2019"),
            ("McAbel and Brookstr-\nöm (2019)", 1,
             "McAbel and Brookström, 2019"),
            ("(Abel-\nBrook et al., 2020)", 2, "Abel-Brook et al., 2020"),
            ("(Ab-\nel-Brook et al., 2020)", 2, "Abel-Brook et al., 2020"),
            ("(Dan-\nish Kite Society, 2018)", 3,
             "Danish Kite Society, 2018"),
        ):
            with self.subTest(text=text):
                (marker,) = find_markers(text)
                self.assertEqual(marker.text, text)
                self.assertEqual(
                    [work.cited_as for work in marker.works], [cited_as])
                self.assertEqual(resolve(marker.works[0], keys), (number,))

    def test_short_name_of_an_organization(self) -> None:
        keys = entry_keys([
            (1, "Danish Society for Kites and Wind. (2018). Rules."),
            (2, "International Panel on Kite Safety. (2018). Strings."),
            (3, "DKO. (2019). Tails."), (4, "Dunn, I. (2018). Wind."),
            (5, "Danish Kite Administration. (2020). One."),
            (6, "Dutch Kite Association. (2020). Two."),
            (7, "WHO. (2021). Kites and health."),
            (8, "U.S. Wind and Kite Administration. (2022). Ice."),
            (9, "World Kite Office [WKO]. (2023). Snow."),
            (10, "WHO Kite Office. (2024). Rain."),
        ])
        self.assertEqual(
            [key.first for key in keys[7:]],
            ["wind and kite administration", "world kite office",
             "who kite office"])
        for text, cited_as, numbers in (
            ("(Danish Society for Kites and Wind [DSKW], 2018)",
             "Danish Society for Kites and Wind, 2018", (1,)),
            ("(see Danish Society for Kites and Wind [DSKW] 2018, p. 3)",
             "Danish Society for Kites and Wind, 2018", (1,)),
            ("Danish Society for Kites and Wind (DSKW, 2018) says",
             "DSKW, 2018", (1,)),
            ("DSKW (2018) says", "DSKW, 2018", (1,)),
            ("(DSK, 2018)", "DSK, 2018", (1,)),
            ("(IPKS, 2018)", "IPKS, 2018", (2,)),
            ("(DKO, 2019)", "DKO, 2019", (3,)),
            ("(DKA, 2020)", "DKA, 2020", (5, 6)),
            ("(WHO, 2021)", "WHO, 2021", (7,)),
            # With or without the country.
            ("(U.S. Wind and Kite Administration, 2022)",
             "Wind and Kite Administration, 2022", (8,)),
            ("US Wind and Kite Administration (2022) says",
             "US Wind and Kite Administration, 2022", (8,)),
            ("(WKA, 2022)", "WKA, 2022", (8,)),
            ("(WKO, 2023)", "WKO, 2023", (9,)),
            ("(World Kite Office, 2023)", "World Kite Office, 2023", (9,)),
            ("(WHO Kite Office, 2024)", "WHO Kite Office, 2024", (10,)),
            ("(Kite Office, 2024)", "Kite Office, 2024", ()),
            # Too little of the name, or no short name.
            ("(DS, 2018)", "DS, 2018", ()),
            ("(SKW, 2018)", "SKW, 2018", ()),
            ("(Dskw, 2018)", "Dskw, 2018", ()),
            ("(D, 2018)", "D, 2018", ()),
        ):
            with self.subTest(text=text):
                (marker,) = find_markers(text)
                self.assertEqual(
                    [work.cited_as for work in marker.works], [cited_as])
                self.assertEqual(resolve(marker.works[0], keys), numbers)

    def test_author_disagreements_do_not_resolve(self) -> None:
        keys = entry_keys([
            (1, "Smith, J., & Wu, C. (2020). A study."),
            (2, "Smith, J. (2021). A single-author study."),
            (3, "Lee, B., Wu, C., & Ode, D. (2020). A study."),
        ])
        for work in (
            self._work("smith", "lee", 2, "2020"),
            self._work("smith", "", 3, "2020"),
            self._work("smith", "", 1, "2020"),
            self._work("lee", "", 2, "2020"),
        ):
            with self.subTest(work=work):
                self.assertEqual(resolve(work, keys), ())

    def test_years_of_two_editions(self) -> None:
        """A new edition is cited by its year, by the first one, or both."""

        keys = entry_keys([
            (1, "Abel, R. (1950/2019). Kites. Sand Press."),
            (2, "Brook, M. (2018). Sand. (Original work published 1940)"),
            (3, "Cole, S. (1940/2017). Wind. Sand Press."),
        ])
        for text, found in (
            ("(Abel 1950/2019)", (1,)), ("(Abel 2019)", (1,)),
            ("(Abel 1950)", (1,)), ("(Brook, 1940/2018)", (2,)),
            ("(Cole 1940/2016)", (3,)), ("(Abel 1940/2018)", ()),
        ):
            with self.subTest(text=text):
                (marker,) = find_markers(text)
                self.assertEqual(resolve(marker.works[0], keys), found)

    def test_reference_without_a_year(self) -> None:
        """A citation with any year means it, if no other reference fits."""

        keys = entry_keys([
            (1, "Abel, R., & Brook, M. Kites. https://kites.example/abel"),
            (2, "Cole, S. Sand. https://kites.example/cole"),
            (3, "Cole, S. (2017). Wind. Sand Press."),
            (4, "Cole, S. Water. https://kites.example/water"),
        ])
        for text, found in (
            ("(Abel and Brook 2019)", (1,)), ("(Abel and Dunn 2019)", ()),
            ("(Cole 2017)", (3,)), ("(Cole 2018)", (2, 4)),
        ):
            with self.subTest(text=text):
                (marker,) = find_markers(text)
                self.assertEqual(resolve(marker.works[0], keys), found)
        self.assertEqual([key.suffix for key in keys], ["", "", "", ""])

    def test_authors_behind_the_first_one(self) -> None:
        """The second one and their number count as far as they are known."""

        keys = entry_keys([
            (1, "Abel, R., Brook, M., & Cole, S. (2019). Kites."),
            (2, "Abel, R., Dunn, I., & Ek, T. (2019). Sand."),
            (3, "Falk, A., & Gran, B. (2018). Wind."),
        ])
        for text, found in (
            ("(Abel, Brook, et al., 2019)", (1,)),
            ("(Abel, Dunn and Ek 2019)", (2,)),
            ("(Abel et al., 2019)", (1, 2)),
            ("(Falk and colleagues, 2018)", (3,)),
            ("(Falk et al., 2018)", ()),
        ):
            with self.subTest(text=text):
                (marker,) = find_markers(text)
                self.assertEqual(resolve(marker.works[0], keys), found)

    def test_unknown_author_count_is_not_a_contradiction(self) -> None:
        keys = entry_keys([
            (1, "Smith, J., and the Ice Study Group. 2020. A study. J 1:2."),
            (2, "Smith, J., & Wu, C. (2020). Another study."),
        ])
        self.assertEqual(
            resolve(self._work("smith", "lee", 2, "2020"), keys),
            (1,),
        )

    def test_same_year_organizations_resolve_separately(self) -> None:
        keys = entry_keys([
            (1, "The pandas development team. 2020. Pandas. Zenodo."),
            (2, "The PyTorch development team. 2020. PyTorch. Zenodo."),
        ])
        for text, number in (
            ("(The pandas development team, 2020)", 1),
            ("(The PyTorch development team, 2020)", 2),
            ("The pandas development team (2020) found", 1),
        ):
            with self.subTest(text=text):
                work = find_markers(text)[0].works[0]
                self.assertEqual(resolve(work, keys), (number,))

    def test_organizations_do_not_resolve_to_other_organizations(self) -> None:
        """Avoid false attribution when only the final word matches.

        """

        entries = entry_keys([
            (1, "Federal Commission. 2020. A report about physics."),
            (2, "African Nations. 2020. A report about physics."),
            (3, "Department of Health. 2020. A public report."),
            (4, "European Commission. 2020. A separate report."),
        ])
        for name, expected in (
            ("European Commission", (4,)),
            ("United Nations", ()),
            ("National Institutes of Health", ()),
        ):
            with self.subTest(name=name):
                work = find_markers(f"({name}, 2020)")[0].works[0]
                self.assertEqual(resolve(work, entries), expected)


if __name__ == "__main__":
    unittest.main()
