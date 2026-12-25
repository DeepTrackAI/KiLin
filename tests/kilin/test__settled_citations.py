"""Test the check of source numbers behind what the user has settled.

The answers are those of the tests of Remember, about small invented projects.
No model is called.

"""

# pylint: disable=C0115:missing-class-docstring
# pylint: disable=C0116:missing-function-docstring
# pylint: disable=C0103:invalid-name

from __future__ import annotations

from pathlib import Path
import unittest

from kilin._settled_citations import remove_settled_citations
from kilin.rag import Evidence


def _passage(citation: int, path: str, text: str) -> Evidence:
    """Create one evidence passage."""

    return Evidence(citation, Path(path), 1, 9, None, text)


class TestRemoveSettledCitations(unittest.TestCase):

    EVIDENCE = (
        _passage(1, "survey_plan.md", (
            "Ten sites are planned, five at hedges and five in open fields. "
            "Every site is recorded on eight nights. A night with rain or "
            "with a wind above 6 m/s is repeated.")),
        _passage(2, "recorders.txt", (
            "Poles. The poles are made of aluminium, in three pieces. They "
            "are kept in the storage room of the museum. The forester "
            "changes the batteries every Monday.")),
        _passage(3, "earlier_surveys.md", (
            "2021. Six sites were recorded in May. There were 14 passes per "
            "night at hedges and 9 in the fields.")),
    )
    SETTLED = (
        "We decided to survey twelve sites, six of each kind.",
        "Remember that the poles are in the garage of the forester now.",
        "We agreed to record every site on five nights.",
        "Please note for later that Ines changes the batteries.",
    )

    def test_citation_goes_if_the_passage_does_not_say_it(self) -> None:
        for answer, expected in (
            ("You decided to survey twelve sites [1].",
             "You decided to survey twelve sites."),
            ("Twelve sites are surveyed, six of each kind. [1] Rain matters.",
             "Twelve sites are surveyed, six of each kind. Rain matters."),
            ("The poles are in the garage of the forester [2].",
             "The poles are in the garage of the forester."),
            ("Ines changes the batteries [1, 2].",
             "Ines changes the batteries."),
            ("- Each site is recorded on five nights [1] [3]\n- Rain [1]",
             "- Each site is recorded on five nights\n- Rain [1]"),
            ("You settled on five nights (Evidence [1], [2]). It rains.",
             "You settled on five nights. It rains."),
            ("Five nights are planned.  \n[1]  \n\nIt can rain [1].",
             "Five nights are planned.\n\nIt can rain [1]."),
            # Only the part that the citation stands behind counts.
            ("You decided on twelve sites [1], while the plan has ten [1].",
             "You decided on twelve sites, while the plan has ten [1]."),
        ):
            with self.subTest(answer=answer):
                result, removed = remove_settled_citations(
                    answer, self.EVIDENCE, self.SETTLED)
                self.assertEqual(result, expected)
                self.assertGreater(removed, 0)

    def test_citation_of_what_a_document_says_stays(self) -> None:
        for answer in (
            "Ten sites are planned [1].",
            "You decided on twelve sites, while the plan names ten [1].",
            "The survey plan has ten sites, not twelve as you decided [1].",
            "Every site is recorded on eight nights [1].",
            "The poles are kept in the storage room of the museum [2].",
            "The forester changes the batteries every Monday [2].",
            "Six sites were recorded in May [3].",
            "The noctule was heard only in the fields [3].",
            "Twelve sites [7].", "Twelve sites [1-3].", "`sites[12]`", "",
        ):
            with self.subTest(answer=answer):
                self.assertEqual(remove_settled_citations(
                    answer, self.EVIDENCE, self.SETTLED), (answer, 0))
        answer = "You decided to survey twelve sites [1]."
        self.assertEqual(
            remove_settled_citations(answer, self.EVIDENCE, ()), (answer, 0))


if __name__ == "__main__":
    unittest.main()
